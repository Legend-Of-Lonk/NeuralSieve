"""Populate a clean native V0.6 DAV2 experiment store.

This is intentionally bounded and resumable.  It never imports legacy rows;
the SQLite unique configuration hash makes rerunning the command safe.
"""
import argparse, json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from itertools import product

from neuralsieve import (CandidateConfiguration, ExperimentRunner, ExperimentStore,
    InputSpec, OutputFieldSpec, OutputSpec, Task, RandomSearch, NoveltySearch,
    ConfigurationEncoder, SurrogateGuidedSearch, TransformPipeline, normalize_cost_record)
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from neuralsieve.transforms import Resize, Grayscale, GaussianBlur, Quantize, QuantizeField, SpatialResizeField

def load_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as stream: return yaml.safe_load(stream)

def candidate_pool():
    inputs = [None, *[Resize(size) for size in (160,128,112,96,88,80,72,68,64,60,56,52,48,44,40,36,32)]]
    outputs = []
    for resolution, bits in product((None,192,128,96,80,72,64,60,48,40,36,32,24,18,12,9,6,4),(32,8,4,2,1)):
        transforms = []
        if resolution is not None: transforms.append(SpatialResizeField("depth", resolution, resolution))
        if bits != 32: transforms.append(QuantizeField("depth", bits))
        outputs.append(tuple(transforms))
    candidates = []
    for input_transform, output_transforms in product(inputs, outputs):
        candidates.append(CandidateConfiguration(() if input_transform is None else (input_transform,), (), output_transforms))
    # Add a small legal set of optional input combinations without making them
    # dominate the basic resolution/precision surface.
    for size in (72,64,48):
        for extra in (Grayscale(), Quantize(2), GaussianBlur(1.0)):
            candidates.append(CandidateConfiguration((Resize(size), extra), (), ()))
    return {candidate.canonical_hash(): candidate for candidate in candidates}

def representation_metadata(sample, pipeline, outputs, sample_count):
    width, height = sample.size if hasattr(sample, "size") else (None, None)
    input_resize = next((t for t in pipeline.input_transforms if t.name == "resize"), None)
    logical = [input_resize.height, input_resize.width, 3] if input_resize else ([height, width, 3] if width and height else None)
    if any(t.name == "grayscale" for t in pipeline.input_transforms) and logical: logical[2] = 1
    output = outputs[0].get("depth") if outputs and isinstance(outputs[0], dict) else None
    output_shape = list(getattr(output, "shape", ())) or None
    output_resize = next((t for t in pipeline.output_transforms if t.name == "spatial_resize_field"), None)
    if output_resize: logical_output = [output_resize.height, output_resize.width]
    else: logical_output = output_shape
    quant = next((t for t in pipeline.output_transforms if t.name == "quantize_field"), None)
    bits = quant.bits if quant else 32
    return {"input": {"original_shape": [height, width, 3] if width and height else None,
                       "logical_shape": logical, "teacher_physical_shape": None,
                       "logical_bits_per_value": 2 if any(t.name == "quantize" for t in pipeline.input_transforms) else 32,
                       "physical_bits_per_value": 32},
            "output": {"original_shape": output_shape, "logical_shape": logical_output,
                       "logical_bits_per_value": bits, "reconstructed_shape_for_eval": output_shape},
            "sample_count": sample_count, "logical_representation": True}

def candidate_from_record(record):
    configuration = record.get("configuration") or {}
    if "transforms" in configuration:
        input_items = [item for item in configuration["transforms"] if item.get("domain") == "input"]
        output_items = [item for item in configuration["transforms"] if item.get("domain") == "output"]
    else:
        input_items, output_items = configuration.get("input_transforms", []), configuration.get("output_transforms", [])
    def build(item):
        name, p = item["name"], item.get("parameters", {})
        if name == "resize": return Resize(p["width"], p.get("height"))
        if name == "grayscale": return Grayscale()
        if name == "gaussian_blur": return GaussianBlur(p["sigma"])
        if name == "quantize": return Quantize(p["bits"])
        if name == "quantize_field": return QuantizeField(p["field"], p["bits"])
        if name == "spatial_resize_field": return SpatialResizeField(p["field"], p["width"], p.get("height"), p.get("method", "area"))
        raise ValueError(name)
    return CandidateConfiguration(tuple(build(item) for item in input_items), configuration.get("model_modifications", ()), tuple(build(item) for item in output_items))

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", required=True); parser.add_argument("--limit", type=int, default=150); parser.add_argument("--dataset-limit", type=int, default=10); parser.add_argument("--seed", type=int, default=7); parser.add_argument("--strategy", choices=("random_novelty", "surrogate", "targeted"), default="random_novelty"); parser.add_argument("--candidate-file"); args = parser.parse_args()
    config = load_yaml(args.config); project = config["external_projects"]["dav2"]; teacher_config = config["teacher"]
    project_spec = type("Project", (), {"path": project["path"]})(); loaded = DAV2Loader().load(project_spec, teacher_config["checkpoint"], model_size=teacher_config.get("model_size", "small"), device=teacher_config.get("device", "auto"), allow_device_fallback=teacher_config.get("allow_device_fallback", False))
    dataset = list(ImageFolderDataset(config["dataset"]["path"]))[:args.dataset_limit]; samples = [item["image"] for item in dataset]
    output_spec = OutputSpec("structured", "continuous", fields={"depth": OutputFieldSpec("spatial", "continuous", dtype="float32", metadata={"semantics":"relative_depth"})})
    task = Task("depth_real_dav2", loaded, samples, DAV2InputAdapter(project["path"], device=loaded.device), DAV2OutputAdapter(), InputSpec("image", "spatial", "continuous", channels=3, dtype="float32"), output_spec)
    runner = ExperimentRunner(task, DepthPreservationEvaluator(), [], seed=args.seed, schema_version="0.6", workers=int(teacher_config.get("workers", 1)) if loaded.device == "cpu" else 1)
    store = ExperimentStore("results/v06_experiments.sqlite3"); pool = list(candidate_pool().values()); rows = store.all(); existing = {r["configuration_hash"] for r in rows}
    proposed = []
    if args.candidate_file:
        with open(args.candidate_file, encoding="utf-8") as stream: candidate_records = json.load(stream)
        proposed = [("targeted", candidate_from_record({"configuration": item})) for item in candidate_records]
    elif args.strategy == "surrogate":
        measured_candidates = [candidate_from_record(row) for row in rows]
        metric_names = ("correlation_preservation", "ordinal_preservation", "edge_f1", "normalized_error", "gradient_magnitude_correlation")
        generator = SurrogateGuidedSearch(pool, args.limit, measured_candidates, [row["metrics"] for row in rows], metric_names, args.seed, exploitation_weight=1.0, uncertainty_weight=.5, novelty_weight=.5)
        proposed = [("surrogate", candidate) for candidate in generator.generate(existing)]
    else:
        groups = [("random", RandomSearch(pool, max(40, args.limit // 4), args.seed)), ("novelty", NoveltySearch(pool, max(40, args.limit // 4), args.seed))]
        for strategy, generator in groups: proposed.extend((strategy, candidate) for candidate in generator.generate(existing))
        proposed.extend(("random", candidate) for candidate in RandomSearch(pool, args.limit, args.seed + 11).generate(existing | {c.canonical_hash() for _, c in proposed}))
    proposed = proposed[:args.limit]; print(f"V0.6.2 candidates proposed: {len(proposed)} / pool {len(pool)}")
    baseline = runner._cached_baseline(); baseline_outputs = baseline[1]
    for index, (strategy, candidate) in enumerate(proposed, 1):
        if candidate.canonical_hash() in existing: continue
        start = time.perf_counter(); pipeline = candidate.to_pipeline(); _, records = runner.run_joint_experiments([pipeline], search_strategy=strategy)
        record = records[0]; raw_costs = record.cost_vector or {}; normalized = normalize_cost_record(raw_costs, len(samples)); outputs = runner._forward_cache.get(CandidateConfiguration(pipeline.input_transforms).canonical_hash(), baseline_outputs)
        native = {"experiment_id": record.experiment_id, "canonical_configuration_hash": candidate.canonical_hash(), "timestamp": record.timestamp,
            "task_id": task.identifier, "teacher_id": "dav2_small", "dataset_id": "image_folder", "dataset_version": str(config["dataset"].get("path")),
            "evaluator_version": "DepthPreservationEvaluator-v0.4", "requirement_profile_version": "profiles-v0.6.2", "proposal_strategy": strategy,
            "input_configuration": [t.to_dict() for t in candidate.input_transforms], "model_configuration": list(candidate.model_modifications),
            "output_configuration": [t.to_dict() for t in candidate.output_transforms], "representation_metadata": representation_metadata(samples[0], pipeline, outputs, len(samples)),
            "raw_metrics": record.candidate_metrics or {}, "normalized_costs": normalized, "runtime": time.perf_counter()-start, "success_status": "measured" if record.error is None else "error"}
        store.add_v06(native); existing.add(candidate.canonical_hash())
        if index % 10 == 0: print(f"measured {index}/{len(proposed)} cache={runner.cache_stats}")
    print("stored", len(store.all()), "cache", runner.cache_stats); store.close()

if __name__ == "__main__": main()
