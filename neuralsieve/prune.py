"""Config-driven physical pruning runner.

Factories provide ``model``, ``samples``, ``backend``, and ``evaluator``.
Backends own architecture-specific discovery and materialization; evaluators
remain authoritative for task quality. Every measured candidate is retained.
"""

import argparse
import builtins
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib
import inspect
import json
import random
import re
from pathlib import Path

from .database import ExperimentStore
from .standard_output import STANDARD_SCHEMA_VERSION, add_physical_candidate


EXHAUSTIVE_STRATEGIES = {"exhaustive", "all", "brute_force"}


def _quality(value, default=-1.0):
    """Return a sortable/displayable quality value for unavailable metrics.

    Evaluators may intentionally report ``None`` when a metric is unavailable.
    Raw evaluator output is preserved, while search/ranking uses a conservative
    sentinel so one unavailable candidate cannot abort the run.
    """
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


class _VisualConsole:
    """Small dependency-free terminal dashboard for an active prune run."""

    def __init__(self):
        self.width = 68
        self.layer_count = 0
        self.current_layer = None
        self.granularity = "—"
        self.resolution = "backend-defined"
        self.current_kind = "—"
        self.event_count = 0
        self.phase = "starting"
        self.last = "Loading NeuralSieve"
        self.events = []
        self.fields = {
            "baseline": "—", "quality": "—", "compression": "—",
            "step": "—", "screened": "—", "promoted": "—",
            "evaluated": "—", "protected": "0", "paths": "—",
            "preparation": "—",
        }

    def configure(self, model, backend, granularity=0):
        """Read only the coarse shape needed for the illustrative diagram."""
        self.granularity = str(granularity)
        capabilities = backend.capabilities() if hasattr(backend, "capabilities") else {}
        levels = capabilities.get("granularity_levels", {})
        level_items = sorted(((int(key), value) for key, value in levels.items()), key=lambda item: item[0])
        self.resolution = " → ".join(value for level, value in level_items if level <= int(granularity)) or "backend-defined"
        for attribute in ("layers", "blocks"):
            container = getattr(getattr(model, "model", model), attribute, None)
            if container is not None:
                try:
                    self.layer_count = len(container)
                    break
                except TypeError:
                    pass
        if not self.layer_count:
            root = getattr(model, "model", model)
            stages = [getattr(root, f"layer{index}", None) for index in range(1, 5)]
            if any(stage is not None for stage in stages):
                self.layer_count = sum(stage is not None for stage in stages)
        if not self.layer_count:
            root = getattr(model, "model", model)
            pretrained = getattr(root, "pretrained", None)
            blocks = getattr(pretrained, "blocks", None)
            if blocks is not None:
                try:
                    self.layer_count = len(blocks)
                except TypeError:
                    pass
        if not self.layer_count:
            capabilities = backend.capabilities() if hasattr(backend, "capabilities") else {}
            self.layer_count = int(capabilities.get("layer_count", 0))

    def _update(self, message):
        text = str(message)
        self.event_count += 1
        self.last = text
        self.events.append(text)
        self.events = self.events[-5:]
        lower = text.lower()
        if "preparing inputs" in lower:
            self.phase = "preparing inputs once"
        elif "parallel_candidates" in lower:
            self.phase = "parallel candidate evaluation"
        elif "baseline" in lower:
            self.phase = "calibrating evaluator"
        elif "screen" in lower:
            self.phase = "screening atomic components"
        elif "promotion pool" in lower:
            self.phase = "promoting promising components"
        elif "beam_step" in lower or "beam step" in lower:
            self.phase = "exploring beam combinations"
        elif "adaptive_analysis" in lower:
            self.phase = "building dependency graph"
        elif "adaptive" in lower and "analysis" in lower:
            self.phase = "building dependency graph"
        elif "saved" in lower:
            self.phase = "writing results"
        if text.startswith("baseline quality"):
            self.fields["baseline"] = text.split()[-1]
        if text.startswith("screen "):
            self.fields["screened"] = "active"
        if "protected components" in lower:
            self.fields["protected"] = text.count("model.")
        layer_match = re.search(r"model\.layers\[(\d+)\]", text)
        block_match = re.search(r"pretrained\.blocks\.(\d+)", text)
        stage_match = re.search(r"model\.layer(\d+)", text)
        if layer_match:
            self.current_layer = int(layer_match.group(1))
        elif block_match:
            self.current_layer = int(block_match.group(1))
        elif stage_match:
            self.current_layer = int(stage_match.group(1)) - 1
        if ".self_attn.group[" in text:
            self.current_kind = "attention group"
        elif ".mlp.fc1[" in text:
            self.current_kind = "MLP group"
        elif ".mlp.unit" in text:
            self.current_kind = "neuron unit"
        elif ".mlp.group[" in text:
            self.current_kind = "MLP group"
        elif layer_match or block_match:
            self.current_kind = "whole layer"
        if "beam_step" in lower and "candidates" in lower:
            match = re.search(r"beam_step\s+(\d+).*best_quality\s+([^ ]+).*best_compression\s+([^ ]+)", text)
            if match:
                self.fields["step"] = match.group(1)
                self.fields["quality"] = match.group(2)
                self.fields["compression"] = f"{float(match.group(3)) * 100:.2f}%"
        if "adaptive_analysis nodes" in lower:
            match = re.search(r"nodes\s+(\d+)\s+edges\s+(\d+)\s+paths\s+(\d+).*refinement_decisions\s+(\d+)", text)
            if match:
                self.fields["paths"] = f"{match.group(3)} paths / {match.group(4)} refinements"

    def preparation_progress(self, current, total):
        """Render backend-owned CPU/input preparation as a live progress step."""
        total = max(0, int(total))
        current = max(0, min(int(current), total)) if total else 0
        self.phase = "preparing inputs once"
        self.fields["preparation"] = f"{current}/{total}" if total else "—"
        self.last = f"preparing input {current}/{total}" if total else "preparing inputs"
        self.events.append(self.last)
        self.events = self.events[-5:]
        self.event_count += 1
        # Pass the current message through ``show`` so its normal update path
        # cannot replace the useful status line with an empty string.
        self.show(self.last)

    @staticmethod
    def _visible_length(text):
        return len(re.sub(r"\033\[[0-9;]*m", "", text))

    def _row(self, text, color=""):
        text = str(text)
        raw = re.sub(r"\033\[[0-9;]*m", "", text)
        rendered = text if len(raw) <= self.width else raw[: self.width]
        padding = " " * max(0, self.width - len(raw))
        reset = "\033[0m" if color else ""
        if color:
            rendered = f"{color}{raw}{reset}"
        return f"│ {rendered}{padding} │"

    def _architecture(self):
        if not self.layer_count:
            return "architecture unavailable"
        count = self.layer_count
        if count <= 16:
            indices = list(range(count))
        else:
            selected = set(range(5)) | set(range(count - 3, count))
            if self.current_layer is not None and 0 <= self.current_layer < count:
                selected.add(self.current_layer)
            indices = sorted(selected)
        nodes = []
        previous = None
        for index in indices:
            if previous is not None and index > previous + 1:
                nodes.append("···")
            marker = "◉" if index == self.current_layer else "○"
            color = "\033[1;33m" if index == self.current_layer else "\033[0;36m"
            nodes.append(f"{color}{marker}{index:02d}\033[0m")
            previous = index
        return "INPUT ─ " + " ─ ".join(nodes) + " ─ OUTPUT"

    def show(self, *args, **kwargs):
        message = " ".join(str(arg) for arg in args)
        self._update(message)
        border = "╭" + "─" * (self.width + 2) + "╮"
        divider = "├" + "─" * (self.width + 2) + "┤"
        # Clear the previous dashboard, including any stale partial frame,
        # before repainting from the terminal's top-left corner.
        lines = ["\033[3J\033[2J\033[H", border]
        lines.append(self._row("NeuralSieve · task-aware structural specialization", "\033[1;35m"))
        lines.append(divider)
        lines.append(self._row(f"Phase        {self.phase}", "\033[1;36m"))
        lines.append(self._row(f"Baseline     {self.fields['baseline']}"))
        lines.append(self._row(f"Beam step    {self.fields['step']}"))
        lines.append(self._row(f"Best quality {self.fields['quality']}", "\033[1;32m"))
        lines.append(self._row(f"Best removed {self.fields['compression']}", "\033[1;32m"))
        lines.append(self._row(f"Protected    {self.fields['protected']}"))
        lines.append(self._row(f"Paths        {self.fields['paths']}"))
        prep = self.fields["preparation"]
        if prep != "—":
            completed, _, total = prep.partition("/")
            try:
                completed_value, total_value = int(completed), int(total)
                width = 28
                filled = int(width * completed_value / max(1, total_value))
                bar = "█" * filled + "░" * (width - filled)
                lines.append(self._row(f"CPU staging  [{bar}] {prep}"))
            except ValueError:
                lines.append(self._row(f"CPU staging  {prep}"))
        lines.append(self._row(f"Granularity  {self.granularity}/10 · {self.current_kind}"))
        lines.append(divider)
        lines.append(self._row("Architecture · current probe highlighted", "\033[1;34m"))
        lines.append(self._row(self._architecture()))
        lines.append(self._row(f"Resolution   {self.resolution}"))
        lines.append(self._row("◉ current component under evaluation   ○ other component", "\033[0;33m"))
        lines.append(divider)
        lines.append(self._row(f"Now: {self.last}", "\033[1;33m"))
        lines.append(divider)
        lines.append(self._row("Recent activity", "\033[1;34m"))
        lines.extend(self._row(f"  {event}") for event in self.events)
        lines.extend([border, "Ctrl-C stops the run; measured candidates remain in SQLite."])
        builtins.print("\n".join(lines), end="", flush=True)


_VISUAL_CONSOLE = None


def print(*args, **kwargs):  # noqa: A001 - intentional module-local output switch
    """Route runner messages to the optional dashboard."""
    if _VISUAL_CONSOLE is not None:
        _VISUAL_CONSOLE.show(*args, **kwargs)
    else:
        builtins.print(*args, **kwargs)


def _load(spec):
    """Load a ``module:attribute`` specification from configuration."""
    module_name, attribute_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), attribute_name)


def _candidate_id(contract_id, sample_count, component_ids, evaluator_version="unknown"):
    """Create a deterministic ID for a measured configuration."""
    config = {
        "schema_version": STANDARD_SCHEMA_VERSION,
        "contract_id": contract_id,
        "evaluator_version": evaluator_version,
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


def _evaluator_identity(evaluator):
    """Return a stable cache namespace for the evaluator implementation."""
    version = getattr(evaluator, "version", None)
    if version:
        return str(version)
    cls = type(evaluator)
    return f"{cls.__module__}.{cls.__qualname__}"


def _predict(backend, model, samples):
    predict_batch = getattr(backend, "predict_batch", None)
    if callable(predict_batch):
        return list(predict_batch(model, samples))
    return [backend.predict(model, sample) for sample in samples]


def _prepare_backend_inputs(backend, samples):
    """Run backend-owned input preparation once when supported."""
    prepare = getattr(backend, "prepare_samples", None)
    if callable(prepare):
        progress = None
        if _VISUAL_CONSOLE is not None:
            progress = _VISUAL_CONSOLE.preparation_progress
        parameters = inspect.signature(prepare).parameters
        if "progress" in parameters:
            prepare(samples, progress=progress)
        else:
            if progress is not None:
                progress(0, len(samples))
            prepare(samples)
            if progress is not None:
                progress(len(samples), len(samples))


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
        and _quality(record.get("evaluator_quality_score")) >= 0
    ]
    ranked = sorted(
        valid,
        key=lambda record: (
            _quality(record.get("evaluator_quality_score")),
            _quality(record.get("compression_fraction"), 0),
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
        best_quality = _quality(ranked[0].get("evaluator_quality_score"))
        selected.extend(
            record
            for record in ranked
            if _quality(record.get("evaluator_quality_score"))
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
            "quality": round(_quality(state.get("quality")), 4),
            "removal_pct": round(
                100 * _quality(state.get("compression_fraction"), 0), 2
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


def _load_protected_components(adaptive):
    """Load a conservative keep list for the current beam search."""
    values = adaptive.get("protected_components", []) or []
    keep_list = adaptive.get("keep_list")
    if keep_list:
        payload = json.loads(Path(keep_list).read_text(encoding="utf-8"))
        values = payload.get("protected_components", payload) if isinstance(payload, dict) else payload
    return sorted({str(value) for value in values})


def _prepare_adaptive_protection(config, output):
    """Generate a keep list from a prior database before a new beam search."""
    adaptive = config.get("adaptive_refinement", {}) or {}
    protected = _load_protected_components(adaptive)
    source_database = adaptive.get("source_database")
    if not adaptive.get("enabled", False) or not source_database or protected:
        return protected, None

    source_output = Path(
        adaptive.get("pre_search_output", str(Path(output) / "pre_search_analysis"))
    )
    source_config = {**config, "database": source_database}
    summary = _run_adaptive_analysis(source_config, source_output)
    keep_path = source_output / "protected_components.json"
    if keep_path.exists():
        protected = _load_protected_components({"keep_list": str(keep_path)})
    return protected, summary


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
    quality = _quality(state.get("quality"))
    return (
        quality >= target_quality,
        -max(0.0, target_quality - quality),
        _quality(state.get("compression_fraction"), 0),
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
    export_analysis(graph, paths, decisions, analysis_output)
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
    output = Path(config.get("output", "results/neuralsieve_prune"))
    stages = search.get("stages", [])
    task_id = config.get(
        "task_identifier", context.get("task_identifier", "neuralsieve_task")
    )
    contract_id = config.get(
        "contract_id", context.get("contract_id", "evaluation_contract")
    )
    evaluator_version = _evaluator_identity(evaluator)
    store = ExperimentStore(
        config.get("database", "results/databases/neuralsieve.sqlite3")
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    print("neuralsieve staged prune: loaded model, samples", len(samples), flush=True)
    print("preparing inputs", len(samples), flush=True)
    _prepare_backend_inputs(backend, samples)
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
        evaluator_version=evaluator_version,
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
        candidate_id = _candidate_id(
            contract_id, len(eval_samples), ids, evaluator_version
        )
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
                evaluator_version=evaluator_version,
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
            evaluator_version=evaluator_version,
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
                    round(_quality(state.get("quality")), 4),
                    "removal_pct",
                    round(100 * _quality(state.get("compression_fraction"), 0), 2),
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
                        round(_quality(item.get("evaluator_quality_score")), 4),
                        "removal_pct",
                        round(100 * _quality(item.get("compression_fraction"), 0), 2),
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
    global _VISUAL_CONSOLE
    _VISUAL_CONSOLE = _VisualConsole() if config.get("_visual", False) else None
    context = _load(config["factory"])(config)
    model = context["model"]
    backend = context["backend"]
    if _VISUAL_CONSOLE is not None:
        _VISUAL_CONSOLE.configure(
            model, backend, (config.get("search", {}) or {}).get("granularity", 0)
        )
    evaluator = context["evaluator"]
    samples = list(context["samples"])
    search = config.get("search", {})
    task_id = config.get(
        "task_identifier", context.get("task_identifier", "neuralsieve_task")
    )
    contract_id = config.get(
        "contract_id", context.get("contract_id", "evaluation_contract")
    )
    evaluator_version = _evaluator_identity(evaluator)
    materialization_workers = max(
        1,
        int(
            search.get(
                "materialization_workers", config.get("materialization_workers", 1)
            )
        ),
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
    output = Path(config.get("output", "results/neuralsieve_prune"))
    protected_components, pre_search_adaptive = _prepare_adaptive_protection(config, output)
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
    print("preparing inputs", len(full_samples), flush=True)
    _prepare_backend_inputs(backend, full_samples)
    store = ExperimentStore(
        config.get("database", "results/databases/neuralsieve.sqlite3")
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    screen_refs = _predict(backend, model, screen_samples)
    full_refs = screen_refs if screen_count == len(full_samples) else _predict(backend, model, full_samples)
    baseline_screen = evaluator.evaluate(screen_refs, screen_refs, screen_samples)
    baseline_full = evaluator.evaluate(full_refs, full_refs, full_samples)
    cache_hits = 0

    def _measure_uncached(ids, refs, measured_samples):
        """Materialize and evaluate one candidate outside the database thread."""
        altered, materialization = backend.materialize(model, list(ids))
        metrics = evaluator.evaluate(
            refs, _predict(backend, altered, measured_samples), measured_samples
        )
        return materialization, metrics

    def _persist_measurement(ids, measured_samples, evidence, parent, materialization, metrics):
        nonlocal cache_hits
        ids = tuple(sorted(set(ids)))
        candidate_id = _candidate_id(
            contract_id, len(measured_samples), ids, evaluator_version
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
            evaluator_version=evaluator_version,
            provenance={
                "search_origin": "neuralsieve_prune",
                "granularity": granularity,
                "promotion_depth": depth,
                "parent_state": list(parent or []),
            },
        )
        return item, False

    def _record_many(candidate_ids, refs, measured_samples, evidence, parent=None):
        """Measure independent candidates concurrently, then persist in order."""
        nonlocal cache_hits
        normalized = [tuple(sorted(set(ids))) for ids in candidate_ids]
        results = {}
        pending = []
        for ids in normalized:
            candidate_id = _candidate_id(
                contract_id, len(measured_samples), ids, evaluator_version
            )
            if candidate_id in results:
                continue
            if store.has(candidate_id):
                cache_hits += 1
                row = store.get(candidate_id)
                results[ids] = ((row.get("metadata") or {}).get("v11_candidate") or {}, True)
            else:
                pending.append(ids)

        def measure(ids):
            return ids, _measure_uncached(ids, refs, measured_samples)

        if materialization_workers > 1 and len(pending) > 1:
            print(
                "parallel_candidates",
                0,
                "/",
                len(pending),
                "workers",
                materialization_workers,
                "phase",
                evidence,
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=materialization_workers) as executor:
                futures = {
                    executor.submit(measure, ids): ids for ids in pending
                }
                measured = []
                for completed, future in enumerate(as_completed(futures), 1):
                    measured.append(future.result())
                    print(
                        "parallel_candidates",
                        completed,
                        "/",
                        len(pending),
                        "workers",
                        materialization_workers,
                        "phase",
                        evidence,
                        flush=True,
                    )
        else:
            measured = [measure(ids) for ids in pending]

        for ids, (materialization, metrics) in measured:
            results[ids] = _persist_measurement(
                ids, measured_samples, evidence, parent, materialization, metrics
            )
        return [results[ids] for ids in normalized]

    def record(ids, refs, measured_samples, evidence, parent=None):
        return _record_many([ids], refs, measured_samples, evidence, parent)[0]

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
        evaluator_version=evaluator_version,
        provenance={"search_origin": "neuralsieve_prune", "granularity": granularity},
    )

    components = _discover_components(backend, model, granularity)
    if protected_components:
        protected = set(protected_components)
        components = [
            component for component in components
            if not any(component == item or component.startswith(item + ".") for item in protected)
        ]
        print("protected components", protected_components, "available search components", len(components), flush=True)
    components = _screen_pool(
        components, atomic_budget, search.get("screen_strategy", "stratified")
    )
    screened = []
    screen_results = _record_many(
        [[component] for component in components],
        screen_refs,
        screen_samples,
        "screening_directly_measured",
    )
    for component, (item, reused) in zip(components, screen_results):
        item["_reused"] = reused
        screened.append(item)
        print(
            "screen",
            component,
            round(_quality(item.get("evaluator_quality_score"), 0), 3),
            "cached" if reused else "measured",
            flush=True,
        )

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
    promotion_results = _record_many(
        [[component] for component in pool[:promote_width]],
        full_refs,
        full_samples,
        "full_directly_measured_promoted",
    )
    for component, (item, reused) in zip(pool[:promote_width], promotion_results):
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
                  "quality", round(_quality(state.get("quality")), 4),
                  "removal_pct", round(100 * _quality(state.get("compression_fraction"), 0), 2),
                  "ids", list(state["ids"]), "testing", len(available), flush=True)
            beam_candidates = [
                tuple(sorted(set(state["ids"]) | {component}))
                for component in available
            ]
            beam_results = _record_many(
                beam_candidates,
                full_refs,
                full_samples,
                "full_directly_measured_beam",
                state["ids"],
            )
            for index, (component, (item, reused)) in enumerate(
                zip(available, beam_results), 1
            ):
                ids = beam_candidates[index - 1]
                quality = item.get("evaluator_quality_score")
                expanded.append({"ids": ids, "quality": quality,
                                 "compression_fraction": item.get("compression_fraction", 0),
                                 "metrics": item.get("metrics", {}),
                                 "candidate_id": item.get("candidate_id")})
                if not reused:
                    evaluated.append(item)
                print("    tested", index, "/", len(available), component,
                      "quality", round(_quality(quality), 4),
                      "removal_pct", round(100 * _quality(item.get("compression_fraction"), 0), 2),
                      "reused" if reused else "measured", flush=True)
        expanded = _deduplicate_states(expanded)
        target = float(search.get("minimum_quality", 0.95))
        beam = sorted(expanded, key=lambda state: _rank_state(state, target), reverse=True)[:beam_width]
        print("beam_step", step, "candidates", len(expanded),
              "unique_states", len(expanded), "best_quality",
              max((_quality(state.get("quality")) for state in expanded), default=None),
              "best_compression", max((_quality(state.get("compression_fraction"), 0) for state in expanded), default=0),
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
        "protected_components": protected_components,
        "adaptive_pre_search": pre_search_adaptive,
        "baseline_screen": baseline_screen,
        "baseline_full": baseline_full,
        "component_count": len(components),
        "screened_count": len(screened),
        "promoted_count": len(promoted),
        "evaluated_count": len(evaluated),
        "cache_hits": cache_hits,
        "evaluations_avoided": cache_hits,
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
    parser.add_argument(
        "--visual",
        action="store_true",
        help="show a compact live TUI instead of verbose pruning logs",
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config["_visual"] = args.visual
    run_from_config(config)


if __name__ == "__main__":
    main()
