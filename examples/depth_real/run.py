import argparse
import json
from pathlib import Path
from neuralsieve import DatasetRequirement, ExperimentRunner, ExhaustiveSearch, InputSpec, OutputFieldSpec, OutputSpec, Task, TransformPipeline, pareto_frontier
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from neuralsieve.transforms import QuantizeField, Resize, SpatialDownsampleField

def load_yaml(path):
    try:
        import yaml
    except ImportError as exc: raise RuntimeError("depth_real requires PyYAML; install it in the external model environment") from exc
    with open(path, encoding="utf-8") as stream: return yaml.safe_load(stream)

def save_diagnostics(samples, identifiers, references, candidates, label, output_dir):
    import numpy as np
    from PIL import Image, ImageDraw
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (sample, reference, candidate) in enumerate(zip(samples, references, candidates)):
        rgb = sample.convert("RGB") if hasattr(sample, "convert") else Image.fromarray(np.asarray(sample).astype("uint8"))
        ref = np.asarray(reference["depth"], dtype=float); cand = np.asarray(candidate["depth"], dtype=float)
        if cand.shape != ref.shape:
            from neuralsieve.depth import DepthPreservationEvaluator
            cand = DepthPreservationEvaluator()._resize(cand, ref.shape)
        def gray(values):
            low, high = values.min(), values.max(); return Image.fromarray(((values-low)/max(high-low, 1e-8)*255).astype("uint8"), mode="L").convert("RGB")
        def edges(values):
            gx, gy = np.gradient(values); magnitude = np.hypot(gx, gy); return gray((magnitude >= np.percentile(magnitude, 90)).astype(float))
        panels = [(rgb, "RGB"), (gray(ref), "reference depth"), (gray(cand), "candidate depth"), (gray(abs(ref-cand)), "absolute difference"), (edges(ref), "reference edges"), (edges(cand), "candidate edges")]
        width, height = max(image.width for image, _ in panels), max(image.height for image, _ in panels) + 24; canvas = Image.new("RGB", (width * 3, height * 2), "white"); draw = ImageDraw.Draw(canvas)
        for panel_index, (image, title) in enumerate(panels):
            image.thumbnail((width, height-24)); x, y = (panel_index % 3) * width, (panel_index // 3) * height; canvas.paste(image, (x, y+24)); draw.text((x+4, y+4), title, fill="black")
        path = output_dir / f"{index:03d}.png"; canvas.save(path)
    print("Saved diagnostics:", output_dir, "for", len(samples), "samples")

def metric_summary(record):
    metrics = record.candidate_metrics or {}
    names = ("correlation_preservation_mean", "normalized_error_mean", "gradient_preservation_mean", "gradient_magnitude_correlation_mean", "edge_f1_mean", "multi_scale_gradient_correlation_mean", "ordinal_preservation_mean")
    return " ".join(f"{name.removesuffix('_mean')}={metrics.get(name, float('nan')):.3f}" for name in names)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml"))); parser.add_argument("--limit", type=int, default=10); parser.add_argument("--visualize", action="store_true", help="save baseline and compressed depth maps side by side"); args = parser.parse_args()
    config = load_yaml(args.config); project = config["external_projects"]["dav2"]; teacher_config = config["teacher"]
    project_spec = type("Project", (), {"path": project["path"]})()
    loaded = DAV2Loader().load(project_spec, teacher_config["checkpoint"], model_size=teacher_config.get("model_size", "small"), device=teacher_config.get("device", "auto"), allow_device_fallback=teacher_config.get("allow_device_fallback", False))
    dataset = list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples = [item["image"] for item in dataset]
    output_spec = OutputSpec("structured", "continuous", fields={"depth": OutputFieldSpec("spatial", "continuous", dtype="float32", metadata={"semantics": "relative_depth", "orientation": "larger_is_nearer"})})
    task = Task("depth_real_dav2", loaded, samples, DAV2InputAdapter(project["path"], device=loaded.device), DAV2OutputAdapter(), InputSpec("image", "spatial", "continuous", metadata={"logical_representation": "raw_rgb"}), output_spec)
    requirements = [DatasetRequirement(metric, **values) for metric, values in config["requirements"].items()]
    result_path = Path("results/depth_real.jsonl"); result_path.parent.mkdir(exist_ok=True)
    if result_path.exists(): result_path.unlink()
    runner = ExperimentRunner(task, DepthPreservationEvaluator(), requirements, result_path=result_path, schema_version="0.4", metadata={"teacher_integration": "dav2", "teacher": loaded.to_dict(), "external_project_path": project["path"], "checkpoint": teacher_config["checkpoint"], "device": loaded.device, "random_seed": None, "input_image_identifiers": [item["identifier"] for item in dataset]})
    print("NeuralSieve Real Model Analysis\n\nTeacher:", loaded.model_name, "\ndevice:", loaded.device, "\nexternal project:", project["path"], "\n\nDataset:", len(samples), "diagnostic images")
    baseline, input_records = runner.run_input_experiments([Resize(size) for size in (384, 256, 192, 128, 96, 72, 64, 48)])
    print("\nINPUT ABLATION")
    for record in input_records: print(record.transform, "PASS" if record.passed else "FAIL", metric_summary(record))
    _, output_records = runner.run_output_experiments([SpatialDownsampleField("depth", factor) for factor in (2, 4, 8)] + [QuantizeField("depth", bits) for bits in (8, 4, 2)])
    print("\nOUTPUT ABLATION")
    for record in output_records: print(record.transform, "PASS" if record.passed else "FAIL", metric_summary(record), record.candidate_estimated_representation_bits, "bits")
    if args.visualize:
        _, reference_outputs, _, _ = runner.run_baseline()
        selected_inputs = {384: Resize(384), 128: Resize(128)}
        for size, transform in selected_inputs.items(): save_diagnostics(samples, [item["identifier"] for item in dataset], reference_outputs, runner._outputs([transform.apply(sample) for sample in samples]), f"resize_{size}", Path("results") / "depth_diagnostics" / f"resize_{size}")
        for factor in (2, 4): save_diagnostics(samples, [item["identifier"] for item in dataset], reference_outputs, [SpatialDownsampleField("depth", factor).apply(output) for output in reference_outputs], f"downsample_{factor}", Path("results") / "depth_diagnostics" / f"downsample_{factor}")
        for bits in (8, 4): save_diagnostics(samples, [item["identifier"] for item in dataset], reference_outputs, [QuantizeField("depth", bits).apply(output) for output in reference_outputs], f"quantize_{bits}", Path("results") / "depth_diagnostics" / f"quantize_{bits}")
    joint_search = ExhaustiveSearch([(), (Resize(128),), (Resize(72),)], [(), (QuantizeField("depth", 8),), (SpatialDownsampleField("depth", 8),)])
    _, joint_records = joint_search.run(runner)
    frontier = pareto_frontier(joint_records)
    print("\nJOINT SEARCH\nEvaluated:", len(joint_records), "Valid:", sum(record.passed for record in joint_records), "Failed:", sum(not record.passed for record in joint_records))
    print("\nPARETO FRONTIER")
    for record in frontier:
        print(record.pipeline_hash, record.cost_vector)
    print("\nBaseline metrics:", json.dumps(baseline, indent=2))

if __name__ == "__main__": main()
