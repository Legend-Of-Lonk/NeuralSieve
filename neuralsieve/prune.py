"""Config-driven physical pruning runner.

Factories provide ``model``, ``samples``, ``backend``, and ``evaluator``.
Backends own architecture-specific discovery and materialization; evaluators
remain authoritative for task quality. Every measured candidate is retained.
"""

import argparse
import hashlib
import importlib
import json
import random
import re
from pathlib import Path

from .database import ExperimentStore
from .standard_output import STANDARD_SCHEMA_VERSION, add_physical_candidate


EXHAUSTIVE_STRATEGIES = {"exhaustive", "all", "brute_force"}


def _load(spec):
    """Load a ``module:attribute`` specification from configuration."""
    module_name, attribute_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), attribute_name)


def _candidate_id(contract_id, sample_count, component_ids):
    """Create a deterministic ID for a measured configuration."""
    config = {
        "schema_version": STANDARD_SCHEMA_VERSION,
        "contract_id": contract_id,
        "sample_count": sample_count,
        "modifications": [
            {
                "component_id": component_id,
                "modification_type": "physical_structural_reduction",
            }
            for component_id in sorted(component_ids)
        ],
    }
    encoded = json.dumps(config, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def _predict(backend, model, samples):
    return [backend.predict(model, sample) for sample in samples]


def _component_region(component):
    """Map a component to a coarse architectural region."""
    pattern = r"(?:model\.)?(?:layers?\[\d+\]|blocks\.\d+|layer\d+)"
    match = re.search(pattern, component)
    return match.group(0) if match else component.split(".", 2)[0]


def _screen_pool(components, budget, strategy="stratified"):
    """Select atomic components while preserving regional coverage."""
    components = list(components)
    if strategy in EXHAUSTIVE_STRATEGIES:
        return components
    if budget <= 0 or budget >= len(components):
        return components
    if strategy not in ("stratified", "round_robin"):
        return components[:budget]

    regions = {}
    for component in components:
        regions.setdefault(_component_region(component), []).append(component)

    buckets = list(regions.values())
    selected = []
    cursor = 0
    while len(selected) < budget and buckets:
        bucket = buckets[cursor % len(buckets)]
        if bucket:
            selected.append(bucket.pop(0))
        buckets = [bucket for bucket in buckets if bucket]
        cursor += 1
    return selected


def _promote_records(
    records,
    width,
    strategy="high_recall",
    keep_top_per_region=1,
    uncertainty_margin=0.05,
    random_controls_per_region=0,
    seed=0,
):
    """Select atomic records for the expensive search frontier."""
    valid = [
        record
        for record in records
        if record.get("removed_components")
        and record.get("evaluator_quality_score", -1) >= 0
    ]
    ranked = sorted(
        valid,
        key=lambda record: (
            record.get("evaluator_quality_score", -1),
            record.get("compression_fraction", 0),
        ),
        reverse=True,
    )

    if strategy in EXHAUSTIVE_STRATEGIES:
        return ranked

    width = max(0, int(width))
    if strategy in ("ranked", "top_k"):
        return ranked[:width] if width else ranked

    grouped = {}
    for record in ranked:
        component = record["removed_components"][0]
        grouped.setdefault(_component_region(component), []).append(record)

    selected = []
    for region_records in grouped.values():
        selected.extend(region_records[: max(1, int(keep_top_per_region))])

    if ranked:
        best_quality = ranked[0].get("evaluator_quality_score", -1)
        selected.extend(
            record
            for record in ranked
            if record.get("evaluator_quality_score", -1)
            >= best_quality - float(uncertainty_margin)
        )

    if random_controls_per_region:
        rng = random.Random(int(seed))
        for region_records in grouped.values():
            remaining = [record for record in region_records if record not in selected]
            rng.shuffle(remaining)
            selected.extend(remaining[: int(random_controls_per_region)])

    unique = []
    seen = set()
    for record in selected + ranked:
        component = record["removed_components"][0]
        if component not in seen:
            unique.append(record)
            seen.add(component)
    return unique[:width] if width else unique


def _beam_leaders(beam, limit=3):
    """Return compact summaries for human-readable beam logging."""
    return [
        {
            "quality": round(float(state.get("quality", -1)), 4),
            "removal_pct": round(
                100 * float(state.get("compression_fraction", 0)), 2
            ),
            "ids": list(state.get("ids", ())),
            "candidate_id": state.get("candidate_id"),
        }
        for state in beam[:limit]
    ]


def _sample_limit(value, total, default):
    if value is None:
        value = default
    if isinstance(value, str) and value.lower() in ("all", "full", "exhaustive"):
        return total
    return max(1, min(int(value), total))


def _discover_components(backend, model, granularity, family=None):
    """Use the richest discovery signature supported by the backend."""
    if family is not None:
        try:
            return list(
                backend.discover_components(
                    model, granularity=granularity, family=family
                )
            )
        except TypeError:
            pass
    try:
        return list(backend.discover_components(model, granularity=granularity))
    except TypeError:
        return list(backend.discover_components(model))


def _deduplicate_states(states):
    """Collapse equivalent combinations reached through different orders."""
    return list({tuple(state["ids"]): state for state in states}.values())


def _rank_state(state, target_quality):
    quality = state["quality"]
    return (
        quality >= target_quality,
        -max(0.0, target_quality - quality),
        state["compression_fraction"],
        quality,
    )


def _write_outputs(output, manifest, beam_payload):
    output.mkdir(parents=True, exist_ok=True)
    (output / "prune_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def _run_adaptive_analysis(config, output):
    """Build a dependency graph from this run when adaptive analysis is enabled.

    This stage consumes measured candidates; it never replaces the physical
    search and never discards candidates.  Architecture-specific subdivision
    remains the responsibility of the configured backend.
    """
    adaptive = config.get("adaptive_refinement", {}) or {}
    if not adaptive.get("enabled", False):
        return None
    database = config.get("database", "results/databases/neuralsieve.sqlite3")
    analysis_output = Path(
        adaptive.get("output", str(Path(output) / "dependency_analysis"))
    )
    from .dependency import (
        build_dependency_graph,
        export_analysis,
        rank_candidate_paths,
        refinement_decisions,
    )

    graph = build_dependency_graph(
        database,
        adaptive.get("metric", "evaluator_quality"),
        float(adaptive.get("evaluator_floor", 0.0)),
    )
    paths = rank_candidate_paths(
        graph,
        beam_width=int(adaptive.get("beam_width", 8)),
        max_depth=int(adaptive.get("max_depth", 4)),
        top_k=int(adaptive.get("top_paths", 20)),
    )
    decisions = refinement_decisions(
        graph,
        paths,
        threshold=float(adaptive.get("refinement_threshold", 0.6)),
        top_k=int(adaptive.get("top_refinements", 10)),
    )
    export_analysis(analysis_output, graph, paths, decisions)
    summary = {
        "output": str(analysis_output),
        "nodes": len(graph.nodes),
        "edges": len(graph.edges),
        "paths": len(paths),
        "refinement_decisions": len(decisions),
        "evidence_status": "derived_dependency_analysis_from_measured_candidates",
    }
    (analysis_output / "adaptive_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        "adaptive_analysis",
        "nodes",
        summary["nodes"],
        "edges",
        summary["edges"],
        "paths",
        summary["paths"],
        "refinement_decisions",
        summary["refinement_decisions"],
        flush=True,
    )
    return summary
    (output / "beam_results.json").write_text(
        json.dumps(beam_payload, indent=2, sort_keys=True), encoding="utf-8"
    )


def _run_staged(config, context):
    """Run configured coarse-to-fine stages before mixed beam search."""
    model = context["model"]
    backend = context["backend"]
    evaluator = context["evaluator"]
    samples = list(context["samples"])
    search = config.get("search", {})
    stages = search.get("stages", [])
    task_id = config.get(
        "task_identifier", context.get("task_identifier", "neuralsieve_task")
    )
    contract_id = config.get(
        "contract_id", context.get("contract_id", "evaluation_contract")
    )
    store = ExperimentStore(
        config.get("database", "results/databases/neuralsieve.sqlite3")
    )
    output = Path(config.get("output", "results/neuralsieve_prune"))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    print("neuralsieve staged prune: loaded model, samples", len(samples), flush=True)
    print("measuring untouched baseline...", flush=True)
    references = _predict(backend, model, samples)
    baseline = evaluator.evaluate(references, references, samples)
    print("baseline quality", baseline.get("evaluator_quality"), flush=True)

    baseline_item = {
        "removed_components": [],
        "parameter_count_before": parameter_count,
        "parameter_count_after": parameter_count,
        "parameter_equivalent_removed": 0,
        "compression_fraction": 0,
        "evaluator_quality_score": baseline.get("evaluator_quality"),
        "metrics": baseline,
        "physical_materialization": {
            "physical_pruning_status": "untouched_baseline",
            "materializer": backend.__class__.__name__,
        },
    }
    add_physical_candidate(
        store,
        baseline_item,
        task_identifier=task_id,
        contract_id=contract_id,
        sample_count=len(samples),
        evidence_status="directly_measured_baseline",
        provenance={"search_origin": "neuralsieve_prune_staged"},
    )

    all_promoted = []
    stage_reports = []
    previous_beams = []

    def measure(ids, evidence, parent=(), measured_samples=None):
        eval_samples = list(measured_samples) if measured_samples is not None else samples
        eval_references = (
            references
            if eval_samples is samples
            else _predict(backend, model, eval_samples)
        )
        ids = tuple(sorted(set(ids)))
        candidate_id = _candidate_id(contract_id, len(eval_samples), ids)
        if store.has(candidate_id):
            row = store.get(candidate_id)
            return (row.get("metadata") or {}).get("v11_candidate") or {}

        try:
            altered, cost = backend.materialize(model, list(ids))
            metrics = evaluator.evaluate(
                eval_references,
                _predict(backend, altered, eval_samples),
                eval_samples,
            )
        except (ValueError, RuntimeError, IndexError) as exc:
            item = {
                "candidate_id": candidate_id,
                "removed_components": list(ids),
                "parameter_count_before": parameter_count,
                "parameter_count_after": None,
                "parameter_equivalent_removed": None,
                "compression_fraction": 0.0,
                "evaluator_quality_score": -1.0,
                "metrics": {},
                "errors": f"{type(exc).__name__}: {exc}",
                "physical_materialization": {
                    "physical_pruning_status": "materialization_failed",
                    "materializer": backend.__class__.__name__,
                    "removed_components": list(ids),
                },
            }
            add_physical_candidate(
                store,
                item,
                task_identifier=task_id,
                contract_id=contract_id,
                sample_count=len(eval_samples),
                evidence_status="materialization_failed",
                provenance={
                    "search_origin": "neuralsieve_prune_staged",
                    "parent_state": list(parent),
                },
            )
            return item

        item = {
            "candidate_id": candidate_id,
            "removed_components": list(ids),
            "parameter_count_before": parameter_count,
            "parameter_count_after": cost.get("parameter_count_after"),
            "parameter_equivalent_removed": cost.get(
                "parameter_equivalent_removed"
            ),
            "compression_fraction": cost.get("compression_fraction", 0),
            "evaluator_quality_score": metrics.get("evaluator_quality"),
            "metrics": metrics,
            "physical_materialization": cost,
        }
        add_physical_candidate(
            store,
            item,
            task_identifier=task_id,
            contract_id=contract_id,
            sample_count=len(eval_samples),
            evidence_status=evidence,
            provenance={
                "search_origin": "neuralsieve_prune_staged",
                "parent_state": list(parent),
            },
        )
        return item

    for stage_index, stage in enumerate(stages):
        name = stage.get("name", f"stage_{stage_index}")
        family = stage.get("family", "combined")
        granularity = int(stage.get("granularity", 10))
        print(
            "starting stage",
            stage_index + 1,
            "/",
            len(stages),
            name,
            "family",
            family,
            flush=True,
        )
        components = _discover_components(backend, model, granularity, family)
        if family == "combined" and all_promoted:
            components = list(dict.fromkeys(all_promoted))
        components = _screen_pool(
            components,
            int(stage.get("atomic_budget", 0)),
            stage.get("screen_strategy", search.get("screen_strategy", "stratified")),
        )
        screen_count = _sample_limit(
            stage.get("screen_samples"), len(samples), min(4, len(samples))
        )
        stage_samples = samples[:screen_count]

        atomic = []
        for index, component in enumerate(components, 1):
            atomic.append(
                measure(
                    [component],
                    "staged_atomic_directly_measured",
                    measured_samples=stage_samples,
                )
            )
            if index == 1 or index % 25 == 0 or index == len(components):
                print("stage", name, "atomic", index, "/", len(components), flush=True)

        promotion_strategy = stage.get(
            "promotion_strategy", search.get("promotion_strategy", "high_recall")
        )
        promoted = _promote_records(
            atomic,
            int(stage.get("promote", len(atomic))),
            promotion_strategy,
            stage.get("keep_top_per_region", search.get("keep_top_per_region", 1)),
            stage.get("uncertainty_margin", search.get("uncertainty_margin", 0.05)),
            stage.get(
                "random_controls_per_region",
                search.get("random_controls_per_region", 0),
            ),
            stage.get("seed", search.get("seed", 0)),
        )
        promoted_ids = [item["removed_components"][0] for item in promoted]
        all_promoted = list(dict.fromkeys(all_promoted + promoted_ids))
        print(
            "stage",
            name,
            "promotion pool",
            len(promoted_ids),
            "strategy",
            promotion_strategy,
            "components",
            promoted_ids[:8],
            flush=True,
        )

        if family == "combined":
            seeds = [state for beam in previous_beams for state in beam]
        else:
            seeds = []
        if not seeds:
            seeds = [
                {
                    "ids": tuple(),
                    "quality": baseline.get("evaluator_quality", 0),
                    "compression_fraction": 0,
                    "metrics": baseline,
                }
            ]

        stage_pool = all_promoted if family == "combined" else promoted_ids
        beam_width = int(stage.get("beam_width", search.get("beam_width", 4)))
        branch_factor = int(
            stage.get("branch_factor", search.get("branch_factor", 8))
        )
        depth = int(stage.get("promotion_depth", 1))
        beam = seeds

        for step in range(depth):
            print(
                "stage",
                name,
                "beam step",
                step + 1,
                "/",
                depth,
                "parent_states",
                len(beam),
                "frontier_pool",
                len(stage_pool),
                "beam_width",
                beam_width,
                "branch_factor",
                branch_factor,
                flush=True,
            )
            expanded = []
            for state_index, state in enumerate(beam, 1):
                available = [
                    component
                    for component in stage_pool
                    if component not in state["ids"]
                ][:branch_factor]
                print(
                    "  parent",
                    state_index,
                    "/",
                    len(beam),
                    "quality",
                    round(float(state.get("quality", -1)), 4),
                    "removal_pct",
                    round(100 * float(state.get("compression_fraction", 0)), 2),
                    "ids",
                    list(state["ids"]),
                    "testing",
                    len(available),
                    flush=True,
                )
                for index, component in enumerate(available, 1):
                    ids = tuple(sorted(set(state["ids"]) | {component}))
                    item = measure(ids, "staged_beam_directly_measured", state["ids"])
                    expanded.append(
                        {
                            "ids": ids,
                            "quality": item.get("evaluator_quality_score", -1),
                            "compression_fraction": item.get("compression_fraction", 0),
                            "metrics": item.get("metrics", {}),
                            "candidate_id": item.get("candidate_id"),
                        }
                    )
                    print(
                        "    tested",
                        index,
                        "/",
                        len(available),
                        component,
                        "quality",
                        round(float(item.get("evaluator_quality_score", -1)), 4),
                        "removal_pct",
                        round(100 * float(item.get("compression_fraction", 0)), 2),
                        "recorded",
                        flush=True,
                    )

            expanded = _deduplicate_states(expanded)
            target = float(stage.get("minimum_quality", search.get("minimum_quality", 0.95)))
            beam = sorted(
                expanded,
                key=lambda state: _rank_state(state, target),
                reverse=True,
            )[:beam_width]
            print("stage", name, "beam leaders", json.dumps(_beam_leaders(beam)), flush=True)
            if not beam:
                break

        previous_beams.append(beam)
        stage_reports.append(
            {
                "name": name,
                "family": family,
                "granularity": granularity,
                "component_count": len(components),
                "promoted_components": promoted_ids,
                "final_beam": beam,
            }
        )

    manifest = {
        "schema_version": STANDARD_SCHEMA_VERSION,
        "task_identifier": task_id,
        "contract_id": contract_id,
        "baseline": baseline,
        "stages": stage_reports,
        "backend": backend.__class__.__name__,
        "backend_capabilities": backend.capabilities()
        if hasattr(backend, "capabilities")
        else {},
        "evidence_status": "directly_measured_staged_physical_search",
    }
    _write_outputs(output, manifest, {"baseline": baseline, "stages": stage_reports})
    store.close()
    return manifest


def run_from_config(config):
    """Run a standard or explicitly staged pruning experiment."""
    context = _load(config["factory"])(config)
    model = context["model"]
    backend = context["backend"]
    evaluator = context["evaluator"]
    samples = list(context["samples"])
    search = config.get("search", {})
    task_id = config.get(
        "task_identifier", context.get("task_identifier", "neuralsieve_task")
    )
    contract_id = config.get(
        "contract_id", context.get("contract_id", "evaluation_contract")
    )
    if search.get("stages"):
        manifest = _run_staged(config, context)
        manifest["adaptive_analysis"] = _run_adaptive_analysis(
            config, config.get("output", "results/neuralsieve_prune")
        )
        staged_output = Path(config.get("output", "results/neuralsieve_prune"))
        staged_output.mkdir(parents=True, exist_ok=True)
        (staged_output / "prune_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        return manifest

    granularity = int(search.get("granularity", 0))
    depth = int(search.get("promotion_depth", search.get("max_depth", 1)))
    beam_width = int(search.get("beam_width", 4))
    branch_factor = int(search.get("branch_factor", 8))
    atomic_budget = int(search.get("atomic_budget", 0))
    promote_width = int(search.get("promote", beam_width))
    screen_count = _sample_limit(
        search.get("screen_samples"), len(samples), min(4, len(samples))
    )
    screen_samples = samples[:screen_count]
    full_samples = samples
    store = ExperimentStore(
        config.get("database", "results/databases/neuralsieve.sqlite3")
    )
    output = Path(config.get("output", "results/neuralsieve_prune"))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    screen_refs = _predict(backend, model, screen_samples)
    full_refs = _predict(backend, model, full_samples)
    baseline_screen = evaluator.evaluate(screen_refs, screen_refs, screen_samples)
    baseline_full = evaluator.evaluate(full_refs, full_refs, full_samples)

    def record(ids, refs, measured_samples, evidence, parent=None):
        ids = tuple(sorted(set(ids)))
        candidate_id = _candidate_id(contract_id, len(measured_samples), ids)
        if store.has(candidate_id):
            row = store.get(candidate_id)
            return (row.get("metadata") or {}).get("v11_candidate") or {}, True
        altered, materialization = backend.materialize(model, list(ids))
        metrics = evaluator.evaluate(
            refs, _predict(backend, altered, measured_samples), measured_samples
        )
        item = {
            "candidate_id": candidate_id,
            "removed_components": list(ids),
            "parameter_count_before": parameter_count,
            "parameter_count_after": materialization.get("parameter_count_after"),
            "parameter_equivalent_removed": materialization.get(
                "parameter_equivalent_removed"
            ),
            "compression_fraction": materialization.get("compression_fraction", 0),
            "evaluator_quality_score": metrics.get("evaluator_quality"),
            "metrics": metrics,
            "physical_materialization": materialization,
        }
        add_physical_candidate(
            store,
            item,
            task_identifier=task_id,
            contract_id=contract_id,
            sample_count=len(measured_samples),
            evidence_status=evidence,
            provenance={
                "search_origin": "neuralsieve_prune",
                "granularity": granularity,
                "promotion_depth": depth,
                "parent_state": list(parent or []),
            },
        )
        return item, False

    baseline_item = {
        "removed_components": [],
        "parameter_count_before": parameter_count,
        "parameter_count_after": parameter_count,
        "parameter_equivalent_removed": 0,
        "compression_fraction": 0.0,
        "evaluator_quality_score": baseline_full.get("evaluator_quality"),
        "metrics": baseline_full,
        "physical_materialization": {
            "physical_pruning_status": "untouched_baseline",
            "materializer": backend.__class__.__name__,
        },
    }
    add_physical_candidate(
        store,
        baseline_item,
        task_identifier=task_id,
        contract_id=contract_id,
        sample_count=len(full_samples),
        evidence_status="directly_measured_baseline",
        provenance={"search_origin": "neuralsieve_prune", "granularity": granularity},
    )

    components = _discover_components(backend, model, granularity)
    components = _screen_pool(
        components, atomic_budget, search.get("screen_strategy", "stratified")
    )
    screened = []
    for component in components:
        item, reused = record(
            [component], screen_refs, screen_samples, "screening_directly_measured"
        )
        item["_reused"] = reused
        screened.append(item)
        print("screen", component, round(item.get("evaluator_quality_score", 0), 3), flush=True)

    promotion_strategy = search.get("promotion_strategy", "high_recall")
    promoted_records = _promote_records(
        screened,
        max(promote_width, branch_factor),
        promotion_strategy,
        search.get("keep_top_per_region", 1),
        search.get("uncertainty_margin", 0.05),
        search.get("random_controls_per_region", 0),
        search.get("seed", 0),
    )
    pool = [record["removed_components"][0] for record in promoted_records]
    print("promotion pool", len(pool), "strategy", promotion_strategy, "components", pool[:8], flush=True)

    promoted = []
    for component in pool[:promote_width]:
        item, reused = record(
            [component], full_refs, full_samples, "full_directly_measured_promoted"
        )
        item["_reused"] = reused
        promoted.append(item)

    beam = [{"ids": tuple(), "quality": baseline_full.get("evaluator_quality", 0),
             "compression_fraction": 0.0, "metrics": baseline_full}]
    evaluated = []
    for step in range(1, max(0, depth) + 1):
        print("beam_step", step, "/", depth, "parent_states", len(beam),
              "frontier_pool", len(pool), "beam_width", beam_width,
              "branch_factor", branch_factor, flush=True)
        expanded = []
        for state_index, state in enumerate(beam, 1):
            available = [component for component in pool if component not in state["ids"]]
            available = available[:branch_factor]
            print("  parent", state_index, "/", len(beam),
                  "quality", round(float(state.get("quality", -1)), 4),
                  "removal_pct", round(100 * float(state.get("compression_fraction", 0)), 2),
                  "ids", list(state["ids"]), "testing", len(available), flush=True)
            for index, component in enumerate(available, 1):
                ids = tuple(sorted(set(state["ids"]) | {component}))
                item, reused = record(ids, full_refs, full_samples,
                                      "full_directly_measured_beam", state["ids"])
                quality = item.get("evaluator_quality_score", -1)
                expanded.append({"ids": ids, "quality": quality,
                                 "compression_fraction": item.get("compression_fraction", 0),
                                 "metrics": item.get("metrics", {}),
                                 "candidate_id": item.get("candidate_id")})
                if not reused:
                    evaluated.append(item)
                print("    tested", index, "/", len(available), component,
                      "quality", round(float(quality), 4),
                      "removal_pct", round(100 * float(item.get("compression_fraction", 0)), 2),
                      "reused" if reused else "measured", flush=True)
        expanded = _deduplicate_states(expanded)
        target = float(search.get("minimum_quality", 0.95))
        beam = sorted(expanded, key=lambda state: _rank_state(state, target), reverse=True)[:beam_width]
        print("beam_step", step, "candidates", len(expanded),
              "unique_states", len(expanded), "best_quality",
              max((state["quality"] for state in expanded), default=None),
              "best_compression", max((state["compression_fraction"] for state in expanded), default=0),
              "leaders", json.dumps(_beam_leaders(beam)), flush=True)
        if not beam:
            break

    manifest = {
        "schema_version": STANDARD_SCHEMA_VERSION,
        "task_identifier": task_id,
        "contract_id": contract_id,
        "granularity": granularity,
        "search": search,
        "backend": backend.__class__.__name__,
        "backend_capabilities": backend.capabilities() if hasattr(backend, "capabilities") else {},
        "baseline_screen": baseline_screen,
        "baseline_full": baseline_full,
        "component_count": len(components),
        "screened_count": len(screened),
        "promoted_count": len(promoted),
        "evaluated_count": len(evaluated),
        "final_beam": beam,
        "evidence_status": "directly_measured_physical_search",
    }
    _write_outputs(output, manifest, {"baseline": baseline_full, "beam": beam, "evaluated": evaluated})
    store.close()
    manifest["adaptive_analysis"] = _run_adaptive_analysis(config, output)
    (output / "prune_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest


def main():
    import yaml

    parser = argparse.ArgumentParser(description="Run NeuralSieve physical pruning")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_from_config(config)


if __name__ == "__main__":
    main()
