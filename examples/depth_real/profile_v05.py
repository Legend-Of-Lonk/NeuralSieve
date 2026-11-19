import argparse
import json
from pathlib import Path
from neuralsieve import DatasetRequirement, ExperimentRunner, InputSpec, OutputFieldSpec, OutputSpec, Task, TorchHookProfiler
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter

def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream: return yaml.safe_load(stream)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); parser.add_argument("--profile", choices=("relaxed", "strict"), default="relaxed"); parser.add_argument("--limit", type=int, default=10); parser.add_argument("--max-components", type=int, default=8); args = parser.parse_args()
    config = load_yaml(args.config); project = config["external_projects"]["dav2"]; teacher_config = config["teacher"]; loaded = DAV2Loader().load(type("Project", (), {"path": project["path"]})(), teacher_config["checkpoint"], model_size=teacher_config.get("model_size", "small"), device=teacher_config.get("device", "auto"), allow_device_fallback=teacher_config.get("allow_device_fallback", False))
    dataset = list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]; samples = [item["image"] for item in dataset]; output_spec = OutputSpec("structured", "continuous", fields={"depth": OutputFieldSpec("spatial", "continuous", dtype="float32", metadata={"semantics": "relative_depth"})})
    task = Task("depth_real_dav2", loaded, samples, DAV2InputAdapter(project["path"], device=loaded.device), DAV2OutputAdapter(), InputSpec("image", "spatial", "continuous"), output_spec); evaluator = DepthPreservationEvaluator(); requirements = [DatasetRequirement(metric, **values) for metric, values in config["profiles"][args.profile].items()]; runner = ExperimentRunner(task, evaluator, requirements)
    _, reference, baseline_metrics, _ = runner.run_baseline(); profiler = TorchHookProfiler(config.get("model_profiling", {}).get("component_types", ("transformer_block", "decoder_group"))); components = profiler.discover_components(loaded.model)
    print("MODEL STRUCTURE", {component.component_type: sum(item.component_type == component.component_type for item in components) for component in components})
    records = []; safe = []
    for component in components[:args.max_components]:
        with profiler.ablate(loaded.model, component): candidate = runner._outputs(samples)
        metrics = evaluator.evaluate(reference, candidate, samples); result = {"schema_version": "0.5", "experiment_type": "model_ablation", "task_contract_id": args.profile, "model": {"name": loaded.model_name, "baseline_parameters": loaded.parameter_count}, "ablated_components": [component.to_dict()], "candidate_metrics": metrics, "estimated_parameters_removed": component.parameter_count_estimate, "estimated_parameters_remaining": loaded.parameter_count - component.parameter_count_estimate, "passed": all(requirement.check(metrics, baseline_metrics)[0] for requirement in requirements)}; records.append(result)
        if result["passed"]: safe.append(component)
        print(component.component_id, component.component_type, component.parameter_count_estimate, "PASS" if result["passed"] else "FAIL", metrics.get("correlation_preservation_mean"), metrics.get("edge_f1_mean"), metrics.get("ordinal_preservation_mean"))
    path = Path("results") / f"model_ablation_{args.profile}.jsonl"; path.parent.mkdir(exist_ok=True)
    with open(path, "w", encoding="utf-8") as stream:
        for record in records: stream.write(json.dumps(record) + "\n")
    print("Safe components:", [component.component_id for component in safe]); print("Physical pruning performed: no; hooks were removed after each test"); print("Saved:", path)

if __name__ == "__main__": main()
