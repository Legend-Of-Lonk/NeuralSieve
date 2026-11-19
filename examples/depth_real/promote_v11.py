"""Promote promising V1.1 screening candidates to larger-sample evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

from neuralsieve import ExperimentStore, InputSpec, OutputFieldSpec, OutputSpec, Task, DAV2StructuredMaterializer, TorchHookProfiler
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
from examples.depth_real.run_v061 import candidate_from_record
from examples.depth_real.run_v1 import evaluator_quality
from examples.depth_real.run_v11 import FOCUS, load_yaml


def pareto_promising(items):
    """Keep candidates not dominated on both quality and compression."""
    frontier = []
    for item in items:
        quality = float(item.get("evaluator_quality_score") or 0.0)
        compression = float(item.get("compression_fraction") or 0.0)
        dominated = any(
            float(other.get("evaluator_quality_score") or 0.0) >= quality
            and float(other.get("compression_fraction") or 0.0) >= compression
            and (
                float(other.get("evaluator_quality_score") or 0.0) > quality
                or float(other.get("compression_fraction") or 0.0) > compression
            )
            for other in items
        )
        if not dominated:
            frontier.append(item)
    return sorted(frontier, key=lambda x: (compression_efficiency(x), float(x.get("compression_fraction") or 0.0)), reverse=True)


def compression_efficiency(item):
    """Compression gained per unit of measured quality loss.

    This is a ranking signal, not a replacement for raw evaluator metrics or
    Pareto dominance. Untouched candidates are intentionally least efficient.
    """
    quality = min(max(float(item.get("evaluator_quality_score") or 0.0), 0.0), 1.0)
    compression = max(float(item.get("compression_fraction") or 0.0), 0.0)
    loss = max(1.0 - quality, 1e-6)
    return 0.0 if compression <= 0.0 else compression / loss


def select_promising(items, limit):
    """Select ratio-efficient, high-quality, and high-compression seeds.

    The one-image screen is noisy, so selection deliberately keeps diverse
    compression levels instead of trusting one scalar or only one frontier.
    """
    candidates = [item for item in items if float(item.get("compression_fraction") or 0.0) > 0.0]
    if not candidates:
        return []
    chosen = {}
    frontier = pareto_promising(candidates)
    for item in frontier:
        chosen[item["candidate_id"]] = item
    ordered_ratio = sorted(candidates, key=lambda x: (compression_efficiency(x), float(x.get("evaluator_quality_score") or 0.0)), reverse=True)
    ordered_quality = sorted(candidates, key=lambda x: (float(x.get("evaluator_quality_score") or 0.0), float(x.get("compression_fraction") or 0.0)), reverse=True)
    ordered_compression = sorted(candidates, key=lambda x: (float(x.get("compression_fraction") or 0.0), float(x.get("evaluator_quality_score") or 0.0)), reverse=True)
    # Keep the strongest ratio, quality, and compression candidates, then fill
    # remaining slots from evenly spaced compression bands.
    for item in ordered_ratio[:limit]: chosen[item["candidate_id"]] = item
    for item in ordered_quality[: max(1, limit // 4)]: chosen[item["candidate_id"]] = item
    for item in ordered_compression[: max(1, limit // 4)]: chosen[item["candidate_id"]] = item
    bands = {}
    for item in candidates:
        band = int(float(item.get("compression_fraction") or 0.0) * 100 // 5)
        if band not in bands or compression_efficiency(item) > compression_efficiency(bands[band]):
            bands[band] = item
    for item in sorted(bands.values(), key=compression_efficiency, reverse=True):
        if len(chosen) >= limit:
            break
        chosen[item["candidate_id"]] = item
    return list(chosen.values())[:limit]


def compatible(candidate):
    blocks = {int(item.split(".blocks.", 1)[1]) for item in candidate if ".mlp.fc1[" not in item}
    mlps = {int(item.split(".blocks.", 1)[1].split(".mlp.fc1", 1)[0]) for item in candidate if ".mlp.fc1[" in item}
    return not blocks & mlps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--contracts", default="results/legacy/v06_measured_contracts.json")
    parser.add_argument("--contract", default="balanced_contract")
    parser.add_argument("--database", default="results/databases/v11_model_experiments.sqlite3")
    parser.add_argument("--screen-samples", type=int, default=1)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--expand", action=argparse.BooleanOptionalAction, default=True, help="expand promoted seeds with one additional compatible reduction")
    args = parser.parse_args()

    config = load_yaml(args.config)
    project = config["external_projects"]["dav2"]
    teacher = config["teacher"]
    loaded = DAV2Loader().load(type("Project", (), {"path": project["path"]})(), teacher["checkpoint"], model_size=teacher.get("model_size", "small"), device=teacher.get("device", "auto"), allow_device_fallback=teacher.get("allow_device_fallback", False))
    dataset = list(ImageFolderDataset(config["dataset"]["path"]))[:args.limit]
    samples = [item["image"] for item in dataset]
    contracts = json.loads(Path(args.contracts).read_text(encoding="utf-8"))
    pipeline = candidate_from_record({"configuration": contracts[args.contract]["configuration"]}).to_pipeline()
    task = Task("depth_real_dav2", loaded, samples, DAV2InputAdapter(project["path"], device=loaded.device), DAV2OutputAdapter(), InputSpec("image", "spatial", "continuous", channels=3, dtype="float32"), OutputSpec("structured", "continuous", fields={"depth": OutputFieldSpec("spatial", "continuous", dtype="float32")}))
    store = ExperimentStore(args.database)
    screening = []
    for row in store.all():
        meta = row.get("metadata") or {}
        item = meta.get("v11_candidate")
        if item and meta.get("contract_id") == args.contract and meta.get("sample_count") == args.screen_samples:
            screening.append(item)
    seeds = select_promising(screening, args.top)
    atoms = [component.component_id for component in TorchHookProfiler(("transformer_block", "mlp_group")).discover_components(loaded.model) if component.component_id in FOCUS or any(component.component_id.startswith(block + ".mlp.fc1[") for block in FOCUS)]
    selected = []
    for seed in seeds:
        removed = tuple(sorted(seed.get("removed_components") or []))
        selected.append((seed, removed, "seed"))
        if args.expand:
            for atom in atoms:
                candidate = tuple(sorted(set(removed) | {atom}))
                if len(candidate) > len(removed) and compatible(candidate):
                    selected.append((seed, candidate, "expanded"))
    unique = {}
    for seed, candidate, origin in selected:
        unique[tuple(candidate)] = (seed, tuple(candidate), origin)
    selected = list(unique.values())
    print("screening_records", len(screening), "seeds", len(seeds), "promoting", len(selected), "samples", len(samples), "expanded", args.expand, flush=True)

    def run(model):
        import torch
        values = []
        for sample in samples:
            prepared = task.input_adapter.adapt(pipeline.apply_input(sample))
            with torch.no_grad():
                depth = model(prepared["tensor"])
            depth = torch.nn.functional.interpolate(depth[:, None], prepared["original_size"], mode="bilinear", align_corners=True)[0, 0].detach().cpu().numpy()
            values.append(pipeline.apply_output(task.output_adapter.adapt(depth)))
        return values

    references = run(loaded.model)
    materializer = DAV2StructuredMaterializer()
    for index, (screened, removed, origin) in enumerate(selected, 1):
        cfg = {"schema_version": "1.1.0", "contract_id": args.contract, "sample_count": len(samples), "modifications": [{"component_id": component, "modification_type": "physical_structural_reduction"} for component in removed]}
        candidate_id = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:20]
        if store.get(candidate_id):
            print(index, "/", len(selected), "cached", removed, flush=True)
            continue
        materialized, result = materializer.materialize_components(loaded.model, removed, "dav2_small")
        metrics = DepthPreservationEvaluator().evaluate(references, run(materialized), samples)
        item = {"candidate_id": candidate_id, "contract_id": args.contract, "removed_components": list(removed), "parameter_count_before": result.parameter_count_before, "parameter_count_after": result.parameter_count_after, "parameter_equivalent_removed": result.parameter_count_before - result.parameter_count_after, "compression_fraction": (result.parameter_count_before - result.parameter_count_after) / result.parameter_count_before, "evaluator_quality_score": evaluator_quality(metrics), "compression_efficiency": compression_efficiency({"compression_fraction": (result.parameter_count_before - result.parameter_count_after) / result.parameter_count_before, "evaluator_quality_score": evaluator_quality(metrics)}), "metrics": metrics, "physical_materialization": result.to_dict(), "promotion_source_candidate_id": screened.get("candidate_id"), "promotion_origin": origin, "promotion_sample_count": len(samples)}
        store.add({"experiment_id": "v11-promotion-" + candidate_id, "configuration_hash": candidate_id, "schema_version": "1.1.0", "task_identifier": "depth_real_dav2", "configuration": cfg, "metrics": metrics, "costs": {"parameter_equivalent_removed": item["parameter_equivalent_removed"], "parameter_equivalent_remaining": result.parameter_count_after, "sample_count": len(samples)}, "runtime_seconds": 0, "metadata": {"v11_candidate": item, "contract_id": args.contract, "sample_count": len(samples), "evidence_status": "directly_measured_promoted_candidate", "promotion_source_candidate_id": screened.get("candidate_id")}}, cfg)
        print(index, "/", len(selected), origin, removed, "quality", round(item["evaluator_quality_score"], 4), flush=True)
    store.close()


if __name__ == "__main__":
    main()
