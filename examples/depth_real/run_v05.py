import argparse
import json
from pathlib import Path
from neuralsieve import DatasetRequirement, ExperimentRunner, InputSpec, OutputFieldSpec, OutputSpec, Task, TaskContract, build_local_cross_product, build_representation_space, compression_ratios, pareto_frontier
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter

def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream: return yaml.safe_load(stream)

def readable_pipeline(record):
    inputs = [f"{item['name']} {item['parameters']}" for item in record.pipeline.get("transforms", []) if item["domain"] == "input"]
    outputs = [f"{item['name']} {item['parameters']}" for item in record.pipeline.get("transforms", []) if item["domain"] == "output"]
    return "Input: " + (" -> ".join(inputs) or "original") + " | Output: " + (" -> ".join(outputs) or "original")

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); parser.add_argument("--profile", choices=("relaxed", "strict", "near_exact"), default="relaxed"); parser.add_argument("--limit", type=int, default=10); args = parser.parse_args()
    config = load_yaml(args.config); project = config["external_projects"]["dav2"]; teacher_config = config["teacher"]; profile = config["profiles"][args.profile]
    project_spec = type("Project", (), {"path": project["path"]})(); loaded = DAV2Loader().load(project_spec, teacher_config["checkpoint"], model_size=teacher_config.get("model_size", "small"), device=teacher_config.get("device", "auto"), allow_device_fallback=teacher_config.get("allow_device_fallback", False))
    dataset = list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples = [item["image"] for item in dataset]
    output_spec = OutputSpec("structured", "continuous", fields={"depth": OutputFieldSpec("spatial", "continuous", dtype="float32", metadata={"semantics": "relative_depth", "orientation": "larger_is_nearer"})})
    task = Task("depth_real_dav2", loaded, samples, DAV2InputAdapter(project["path"], device=loaded.device), DAV2OutputAdapter(), InputSpec("image", "spatial", "continuous", metadata={"logical_representation": "raw_rgb"}), output_spec)
    requirements = [DatasetRequirement(metric, **values) for metric, values in profile.items()]
    result_path = Path("results") / f"depth_real_v05_{args.profile}.jsonl"; result_path.parent.mkdir(exist_ok=True)
    if result_path.exists(): result_path.unlink()
    configured_workers = int(teacher_config.get("workers", 1)); workers = configured_workers if loaded.device == "cpu" else 1
    runner = ExperimentRunner(task, DepthPreservationEvaluator(), requirements, result_path=result_path, schema_version="0.5", workers=workers, metadata={"evaluator_profile": args.profile, "teacher_integration": "dav2", "teacher": loaded.to_dict(), "device": loaded.device, "workers": workers, "input_image_identifiers": [item["identifier"] for item in dataset]})
    input_options, output_options = build_representation_space(config, "depth")
    baseline_samples, reference, baseline_metrics, baseline_output_bits = runner.run_baseline(); baseline_input_bits = 0
    if samples and hasattr(samples[0], "size"): baseline_input_bits = samples[0].size[0] * samples[0].size[1] * 3 * 32
    print(f"TASK CONTRACT SEARCH ({args.profile})\nDataset: {len(samples)} images")
    _, input_records = runner.run_input_experiments([option[0] for option in input_options[1:]])
    isolated_output_transforms = []
    for option in output_options[1:]:
        if len(option) == 1: isolated_output_transforms.append(option[0])
    _, output_records = runner.run_output_experiments(isolated_output_transforms)
    input_by_size = sorted(input_records, key=lambda r: r.transform["parameters"].get("width", 10**9), reverse=True)
    output_passes = [r for r in output_records if r.passed]
    print("\nINPUT CLIFF")
    for record in input_by_size: print(record.transform["parameters"], "PASS" if record.passed else "FAIL", record.candidate_metrics.get("gradient_magnitude_correlation_mean"), record.candidate_metrics.get("ordinal_preservation_mean"))
    print("\nOUTPUT CLIFF")
    for record in output_records: print(record.transform, "PASS" if record.passed else "FAIL", record.candidate_metrics.get("edge_f1_mean"), record.candidate_estimated_representation_bits)
    joint_candidates, neighborhood = build_local_cross_product(input_records, output_records, config, "depth"); _, joint_records = runner.run_joint_experiments(joint_candidates, search_strategy="local_cross_product")
    frontier = pareto_frontier(joint_records); print(f"\nJOINT SEARCH — LOCAL CROSS PRODUCT\nNeighborhood: {json.dumps(neighborhood)}\nEvaluated: {len(joint_records)}\nValid: {sum(r.passed for r in joint_records)}\nFailed: {sum(not r.passed for r in joint_records)}")
    print("\nPARETO FRONTIER — REPRESENTATION COMPRESSION")
    for record in frontier:
        cost = record.cost_vector or {}; ratios = compression_ratios(baseline_input_bits, cost.get("estimated_input_bits"), baseline_output_bits, cost.get("estimated_output_bits")); print(f"\nCandidate {record.pipeline_hash}\n{readable_pipeline(record)}\nInput bits: {cost.get('estimated_input_bits')}  Output bits: {cost.get('estimated_output_bits')}\nCompression ratios: {ratios}\nMetrics: {json.dumps(record.candidate_metrics, sort_keys=True)}\nPASS runtime={cost.get('runtime_seconds')}")
    valid_joint = [r for r in joint_records if r.passed and r.cost_vector]; best = min(valid_joint, key=lambda r: (r.cost_vector["estimated_input_bits"] or 10**99) + (r.cost_vector["estimated_output_bits"] or 10**99)) if valid_joint else None
    if best:
        input_resize = next((item for item in best.pipeline["transforms"] if item["domain"] == "input" and item["name"] == "resize"), None); input_resolution = [input_resize["parameters"]["width"], input_resize["parameters"]["height"]] if input_resize else "original"
        output_resize = next((item for item in best.pipeline["transforms"] if item["domain"] == "output" and item["name"] == "spatial_resize_field"), None); output_resolution = [output_resize["parameters"]["width"], output_resize["parameters"]["height"]] if output_resize else "original"
        output_quant = next((item for item in best.pipeline["transforms"] if item["domain"] == "output" and item["name"] == "quantize_field"), None); output_bits = output_quant["parameters"]["bits"] if output_quant else 32
        contract = TaskContract(args.profile, {"resolution": input_resolution, "channels": 3, "bits": 32}, {"resolution": output_resolution, "bits": output_bits}, profile, best.candidate_metrics, {"baseline_input_bits": baseline_input_bits, "baseline_output_bits": baseline_output_bits, **(best.cost_vector or {})})
        contract_path = Path("results") / f"task_contract_{args.profile}.json"; contract.save(contract_path); print("\nDISCOVERED TASK CONTRACT:", contract_path)

if __name__ == "__main__": main()
