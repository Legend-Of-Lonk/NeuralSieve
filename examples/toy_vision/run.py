import json
import random
from pathlib import Path
from neuralsieve import CallableInputAdapter, CallableOutputAdapter, Evaluator, ExhaustiveSearch, ExperimentRunner, InputSpec, Minimum, OutputFieldSpec, OutputSpec, Task, TransformPipeline, pareto_frontier
from neuralsieve.transforms import DropField, GaussianBlur, Grayscale, Quantize, QuantizeField, Resize, RoundField, SpatialDownsampleField

def make_images(seed=7, count=5, size=32):
    rng = random.Random(seed); images = []
    for _ in range(count):
        image = []
        for y in range(size):
            row = []
            for x in range(size):
                gradient = (x + y) / (2 * (size - 1)); circle = float((x-size/2)**2 + (y-size/2)**2 < (size*.22)**2); checker = float((x//3 + y//3) % 2)
                row.append([max(0, min(1, .45*gradient + .4*circle + .15*checker + rng.uniform(-.01, .01))), gradient, checker])
            image.append(row)
        images.append(image)
    return images

def teacher(image):
    height, width = len(image), len(image[0])
    value = lambda pixel: sum(pixel) / len(pixel)
    pixels = [pixel for row in image for pixel in row]
    center = [image[y][x] for y in range(height//4, 3*height//4) for x in range(width//4, 3*width//4)]
    edge = sum(abs(value(image[y][x]) - value(image[y][x-1])) for y in range(height) for x in range(1, width)) / (height * (width - 1))
    return {"global_mean": sum(map(value, pixels))/len(pixels), "center_mean": sum(map(value, center))/len(center), "edge_energy": edge}

class ToyEvaluator(Evaluator):
    def evaluate(self, references, candidates, samples):
        # These are deliberately simple toy tolerances: edge structure is more
        # sensitive than low-frequency means, but remains numerically readable.
        scales = {"global_mean": 2, "center_mean": 2, "edge_energy": 2}
        def preservation(key):
            scores = []
            for reference, candidate in zip(references, candidates):
                if key not in candidate:
                    scores.append(0.0)
                else:
                    scores.append(max(0, 1 - abs(reference[key] - candidate[key]) * scales[key]))
            return sum(scores) / len(scores)
        return {"global_preservation": preservation("global_mean"), "center_preservation": preservation("center_mean"), "edge_preservation": preservation("edge_energy")}

def main():
    output_spec = OutputSpec("structured", "continuous", fields={
        "global_mean": OutputFieldSpec("global", "continuous", dtype="float32"),
        "center_mean": OutputFieldSpec("global", "continuous", dtype="float32"),
        "edge_energy": OutputFieldSpec("global", "continuous", dtype="float32"),
    })
    task = Task("toy_vision", teacher, make_images(), CallableInputAdapter(lambda sample: sample), CallableOutputAdapter(lambda output: output), InputSpec("image", "spatial", "continuous", (32, 32, 3), "float32", 3), output_spec)
    transforms = [Resize(size) for size in (24, 20, 16, 12, 8, 4)] + [Grayscale(), GaussianBlur(1), GaussianBlur(2), Quantize(2)]
    results = Path("results"); results.mkdir(exist_ok=True); path = results / "toy_vision.jsonl"
    if path.exists(): path.unlink()
    requirements = [Minimum("global_preservation", .95), Minimum("center_preservation", .95), Minimum("edge_preservation", .90)]
    runner = ExperimentRunner(task, ToyEvaluator(), requirements, seed=7, result_path=path)
    baseline, records = runner.run_input_experiments(transforms)
    print("NeuralSieve Task: toy_vision\n\nBaseline:")
    for name, value in baseline.items(): print(f"{name}: {value:.3f}")
    print("\nINPUT TRANSFORM SEARCH")
    for record in records:
        label = f"{record.transform['name']} {record.transform['parameters']}"
        failed = [item["metric"] for item in record.requirement_results if not item["passed"]]
        print(f"{label}: {'PASS' if record.passed else 'FAIL'}" + (f" ({', '.join(failed)})" if failed else ""))
    output_transforms = [
        DropField("global_mean"), DropField("center_mean"), DropField("edge_energy"),
        QuantizeField("global_mean", 8), QuantizeField("global_mean", 4), QuantizeField("global_mean", 2),
        QuantizeField("center_mean", 4), QuantizeField("edge_energy", 4), QuantizeField("edge_energy", 2),
        RoundField("global_mean", 2), RoundField("center_mean", 1), RoundField("edge_energy", 1),
        SpatialDownsampleField("global_mean", 2),
    ]
    _, output_records = runner.run_output_experiments(output_transforms)
    print("\nOUTPUT TRANSFORM SEARCH")
    for record in output_records:
        failed = [item["metric"] for item in record.requirement_results if not item["passed"]]
        before, after = record.baseline_estimated_representation_bits, record.candidate_estimated_representation_bits
        status = "SKIP" if record.incompatibility_reason else ("PASS" if record.passed else "FAIL")
        detail = f" ({', '.join(failed)})" if failed else (f" ({record.incompatibility_reason})" if record.incompatibility_reason else "")
        size = f"; representation: {before} bits -> {after} bits" if before is not None and after is not None else ""
        print(f"{record.transform['name']} {record.transform['parameters']}: {status}{detail}{size}")
    input_options = [
        (), (Resize(24),), (Resize(20),), (Resize(16),), (Grayscale(),),
        (Resize(24), Grayscale()), (Resize(24), Quantize(2)),
        (Resize(24), Grayscale(), Quantize(2)), (GaussianBlur(1),),
    ]
    output_options = [
        (), (DropField("global_mean"),), (DropField("center_mean"),), (DropField("edge_energy"),),
        (QuantizeField("global_mean", 4),), (QuantizeField("center_mean", 4),),
        (QuantizeField("edge_energy", 4),),
        (QuantizeField("global_mean", 4), QuantizeField("edge_energy", 4)),
        (QuantizeField("global_mean", 4), QuantizeField("center_mean", 4), QuantizeField("edge_energy", 4)),
        (QuantizeField("global_mean", 2), QuantizeField("edge_energy", 2)),
    ]
    joint_path = results / "toy_vision_joint.jsonl"
    if joint_path.exists(): joint_path.unlink()
    joint_runner = ExperimentRunner(task, ToyEvaluator(), requirements, seed=7, result_path=joint_path)
    search = ExhaustiveSearch(input_options, output_options)
    _, joint_records = search.run(joint_runner)
    valid = [record for record in joint_records if record.passed]
    skipped = [record for record in joint_records if record.compatibility_status == "incompatible"]
    frontier = pareto_frontier(joint_records)
    print(f"\nJOINT SEARCH\n\nEvaluated: {len(joint_records)} pipelines\nValid: {len(valid)}\nFailed requirements: {len(joint_records)-len(valid)-len(skipped)}\nSkipped incompatible: {len(skipped)}")
    print("\nPARETO FRONTIER")
    print("ID                 input_bits  output_bits  runtime_ms")
    for record in frontier:
        cost = record.cost_vector or {}; print(f"{record.pipeline_hash:<18} {str(cost.get('estimated_input_bits')):>10}  {str(cost.get('estimated_output_bits')):>11}  {cost.get('runtime_seconds', 0)*1000:>10.3f}")
    print("\nFRONTIER DETAILS")
    for number, record in enumerate(frontier, 1):
        print(f"Candidate #{number} ({record.pipeline_hash}) PASS")
        print(json.dumps(record.pipeline, indent=2))
    failed = next((record for record in joint_records if not record.passed and not record.compatibility_status == "incompatible"), None)
    if failed:
        print("\nFAILED PIPELINE")
        print(json.dumps({"pipeline": failed.pipeline, "failed_metrics": [item["metric"] for item in failed.requirement_results if not item["passed"]]}, indent=2))
    print("\nExample V0.3 joint experiment record:")
    print(json.dumps(joint_records[0].to_dict(), indent=2))

if __name__ == "__main__": main()
