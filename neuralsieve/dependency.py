"""Task-specific conditional dependency graphs.

This module is deliberately analysis-first. It consumes measurements already
stored by NeuralSieve and proposes where refinement should happen. A graph
edge is evidence of a conditional structural relationship, not a mechanistic
claim and not proof of an execution path.
"""

import argparse
import csv
import json
import statistics
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .database import ExperimentStore


@dataclass
class StructuralNode:
    """A component in the backend-defined structural hierarchy."""

    node_id: str
    parent_id: str | None
    granularity: str
    component_type: str
    module_path: str
    structural_cost: float | None = None
    physically_materializable: bool | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class DependencyEdge:
    """A signed directed conditional-importance relationship."""

    source: str
    target: str
    metric: str
    baseline_importance: float | None
    conditional_importance: float | None
    delta_importance: float | None
    interaction_residual: float | None
    sample_count: int | None
    saturated: bool
    identifiable: bool
    evidence_status: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class CandidateDependencyPath:
    """A bounded, scored path proposed for further structural refinement."""

    path_id: str
    nodes: list[str]
    edges: list[dict]
    score: float
    structural_cost: float
    evidence_status: str = "candidate_dependency_path"

    def to_dict(self):
        return asdict(self)


@dataclass
class RefinementDecision:
    """A recommendation to subdivide one currently observed component."""

    node_id: str
    refinement_score: float
    direct_importance: float
    conditional_interaction: float
    state_instability: float
    path_participation: float
    recommended_action: str
    evidence_status: str = "derived_refinement_decision"

    def to_dict(self):
        return asdict(self)


def _metric_value(candidate, metric):
    metrics = candidate.get("metrics") or {}
    if metric in metrics:
        return metrics[metric]
    return candidate.get("evaluator_quality_score")


def _candidate_from_row(row):
    return (row.get("metadata") or {}).get("v11_candidate") or {}


def _sample_count(row, candidate):
    return int(
        candidate.get("metrics", {}).get("sample_count")
        or (row.get("metadata") or {}).get("sample_count")
        or 0
    )


def _best_measurements(database):
    """Load one consistent, largest-sample measurement per modification set."""
    store = ExperimentStore(database)
    selected = {}
    for row in store.all():
        candidate = _candidate_from_row(row)
        components = tuple(sorted(candidate.get("removed_components") or []))
        if not candidate:
            continue
        count = _sample_count(row, candidate)
        previous = selected.get(components)
        if previous is None or count >= previous[0]:
            selected[components] = (count, candidate, row)
    store.close()
    return {components: value for components, value in selected.items()}


def _infer_node(component_id):
    """Infer a conservative hierarchy from common NeuralSieve IDs."""
    layer_match = re.search(r"(.*layers?\[\d+\])", component_id)
    layer_id = layer_match.group(1) if layer_match else component_id
    if ".self_attn.group[" in component_id:
        parent = f"{layer_id}.self_attn"
        return StructuralNode(
            component_id,
            parent,
            "attention_group",
            "attention_group",
            parent,
            physically_materializable=True,
        )
    if ".mlp.unit" in component_id:
        parent = f"{layer_id}.mlp"
        return StructuralNode(
            component_id,
            parent,
            "neuron_group",
            "mlp_neuron_group",
            parent,
            physically_materializable=True,
        )
    if ".mlp.group[" in component_id:
        parent = f"{layer_id}.mlp"
        return StructuralNode(
            component_id,
            parent,
            "mlp_group",
            "mlp_group",
            parent,
            physically_materializable=True,
        )
    if re.search(r"layers?\[\d+\]$", component_id):
        return StructuralNode(
            component_id,
            None,
            "layer",
            "transformer_layer",
            component_id,
            physically_materializable=True,
        )
    return StructuralNode(
        component_id,
        None,
        "component",
        "unknown",
        component_id,
        physically_materializable=None,
    )


def _normalise(value, values):
    valid = [float(item) for item in values if item is not None]
    if not valid or value is None:
        return 0.0
    low, high = min(valid), max(valid)
    if high == low:
        return 1.0 if float(value) > 0 else 0.0
    return max(0.0, min(1.0, (float(value) - low) / (high - low)))


class DependencyGraph:
    """A task- and metric-specific directed dependency graph."""

    def __init__(self, task_identifier=None, contract_id=None, metric="evaluator_quality"):
        self.task_identifier = task_identifier
        self.contract_id = contract_id
        self.metric = metric
        self.nodes = {}
        self.edges = []
        self.node_importance = {}
        self.measurement_summary = {}

    def to_dict(self):
        return {
            "schema_version": "adaptive_dependency_graph.v1",
            "task_identifier": self.task_identifier,
            "contract_id": self.contract_id,
            "metric": self.metric,
            "nodes": [node.to_dict() for node in self.nodes.values()],
            "edges": [edge.to_dict() for edge in self.edges],
            "node_importance": self.node_importance,
            "measurement_summary": self.measurement_summary,
            "evidence_status": "derived_from_measured_structural_ablations",
        }


def build_dependency_graph(
    database,
    metric="evaluator_quality",
    floor=0.0,
    saturation_epsilon=1e-9,
):
    """Build directed edges from baseline, single, and pair measurements.

    For a measured pair ``A,B``, the same final pair state yields two directed
    conditional estimates:

    ``I(A | M-B) = E(M-B) - E(M-A-B)``
    ``I(B | M-A) = E(M-A) - E(M-A-B)``

    This is valid only when the records share the selected sample set. The
    loader chooses the largest available sample count for each modification
    set and records that choice in the graph summary.
    """
    measurements = _best_measurements(database)
    baseline_record = measurements.get(())
    if baseline_record is None:
        raise ValueError("dependency graph requires an untouched baseline")
    baseline = _metric_value(baseline_record[1], metric)
    if baseline is None:
        raise ValueError(f"baseline metric unavailable: {metric}")

    graph = DependencyGraph(metric=metric)
    graph.measurement_summary = {
        "database": str(database),
        "baseline_quality": baseline,
        "baseline_sample_count": baseline_record[0],
        "measurement_sets": len(measurements),
    }

    singles = {
        components[0]: value
        for components, value in measurements.items()
        if len(components) == 1
    }
    pairs = {
        components: value
        for components, value in measurements.items()
        if len(components) == 2
    }

    for component, (_, candidate, _) in singles.items():
        node = _infer_node(component)
        graph.nodes.setdefault(node.node_id, node)
        quality = _metric_value(candidate, metric)
        if quality is not None:
            graph.node_importance[component] = max(0.0, baseline - quality)

    for components, (sample_count, pair, _) in pairs.items():
        left, right = components
        if left not in singles or right not in singles:
            continue
        left_quality = _metric_value(singles[left][1], metric)
        right_quality = _metric_value(singles[right][1], metric)
        pair_quality = _metric_value(pair, metric)
        if None in (left_quality, right_quality, pair_quality):
            continue

        left_importance = baseline - left_quality
        right_importance = baseline - right_quality
        pair_degradation = baseline - pair_quality
        residual = pair_degradation - left_importance - right_importance

        graph.nodes.setdefault(left, _infer_node(left))
        graph.nodes.setdefault(right, _infer_node(right))

        # Removing right creates the base state for probing left, so the edge
        # direction is right -> left. The reverse direction is stored too.
        graph.edges.append(
            DependencyEdge(
                source=right,
                target=left,
                metric=metric,
                baseline_importance=left_importance,
                conditional_importance=right_quality - pair_quality,
                delta_importance=(right_quality - pair_quality) - left_importance,
                interaction_residual=residual,
                sample_count=sample_count,
                saturated=right_quality <= floor + saturation_epsilon,
                identifiable=right_quality > floor + saturation_epsilon,
                evidence_status="derived_dependency_edge",
                metadata={"source_pair_candidate": pair.get("candidate_id")},
            )
        )
        graph.edges.append(
            DependencyEdge(
                source=left,
                target=right,
                metric=metric,
                baseline_importance=right_importance,
                conditional_importance=left_quality - pair_quality,
                delta_importance=(left_quality - pair_quality) - right_importance,
                interaction_residual=residual,
                sample_count=sample_count,
                saturated=left_quality <= floor + saturation_epsilon,
                identifiable=left_quality > floor + saturation_epsilon,
                evidence_status="derived_dependency_edge",
                metadata={"source_pair_candidate": pair.get("candidate_id")},
            )
        )

    graph.measurement_summary.update(
        {
            "single_count": len(singles),
            "pair_count": len(pairs),
            "directed_edge_count": len(graph.edges),
            "identifiable_edge_count": sum(edge.identifiable for edge in graph.edges),
            "saturated_edge_count": sum(edge.saturated for edge in graph.edges),
        }
    )
    return graph


def rank_candidate_paths(graph, beam_width=8, max_depth=4, top_k=20):
    """Rank bounded positive-dependency paths without repeating nodes."""
    adjacency = {}
    for edge in graph.edges:
        if (
            not edge.identifiable
            or edge.delta_importance is None
            or edge.delta_importance <= 0
        ):
            continue
        adjacency.setdefault(edge.source, []).append(edge)

    frontier = []
    for source, edges in adjacency.items():
        for edge in edges:
            frontier.append(([source, edge.target], [edge], max(0.0, edge.delta_importance)))

    complete = []
    for _ in range(max_depth):
        next_frontier = []
        for nodes, edges, score in frontier:
            complete.append((nodes, edges, score))
            if len(nodes) >= max_depth + 1:
                continue
            for edge in adjacency.get(nodes[-1], []):
                if edge.target in nodes:
                    continue
                next_frontier.append(
                    (nodes + [edge.target], edges + [edge], score + max(0.0, edge.delta_importance))
                )
        frontier = sorted(next_frontier, key=lambda item: item[2], reverse=True)[:beam_width]
        if not frontier:
            break

    paths = []
    for index, (nodes, edges, score) in enumerate(
        sorted(complete, key=lambda item: item[2], reverse=True)[:top_k]
    ):
        paths.append(
            CandidateDependencyPath(
                path_id=f"path-{index:04d}",
                nodes=nodes,
                edges=[edge.to_dict() for edge in edges],
                score=score,
                structural_cost=sum(
                    graph.nodes[node].structural_cost or 0
                    for node in nodes
                    if node in graph.nodes
                ),
            )
        )
    return paths


def refinement_decisions(graph, paths, threshold=0.6, top_k=10):
    """Rank components for backend-specific subdivision."""
    importance_values = list(graph.node_importance.values())
    interaction_values = {}
    for edge in graph.edges:
        if edge.identifiable and edge.delta_importance is not None:
            interaction_values[edge.source] = max(
                interaction_values.get(edge.source, 0.0),
                max(0.0, edge.delta_importance),
            )
            interaction_values[edge.target] = max(
                interaction_values.get(edge.target, 0.0),
                max(0.0, edge.delta_importance),
            )
    path_counts = {}
    for path in paths:
        for node in path.nodes:
            path_counts[node] = path_counts.get(node, 0) + 1

    delta_by_node = {}
    for edge in graph.edges:
        if edge.identifiable and edge.delta_importance is not None:
            delta_by_node.setdefault(edge.source, []).append(edge.delta_importance)
            delta_by_node.setdefault(edge.target, []).append(edge.delta_importance)
    instability_values = {
        node: statistics.pstdev(values)
        for node, values in delta_by_node.items()
        if len(values) > 1
    }

    decisions = []
    for node_id in graph.nodes:
        direct = _normalise(graph.node_importance.get(node_id, 0), importance_values)
        interaction = _normalise(interaction_values.get(node_id, 0), interaction_values.values())
        instability = _normalise(instability_values.get(node_id, 0), instability_values.values())
        participation = _normalise(path_counts.get(node_id, 0), path_counts.values())
        score = 0.4 * direct + 0.3 * interaction + 0.2 * instability + 0.1 * participation
        if score < threshold:
            continue
        decisions.append(
            RefinementDecision(
                node_id=node_id,
                refinement_score=score,
                direct_importance=direct,
                conditional_interaction=interaction,
                state_instability=instability,
                path_participation=participation,
                recommended_action="subdivide_if_backend_supports",
            )
        )
    return sorted(decisions, key=lambda item: item.refinement_score, reverse=True)[:top_k]


def export_analysis(graph, paths, decisions, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "dependency_graph.json").write_text(
        json.dumps(graph.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    (output / "candidate_paths.json").write_text(
        json.dumps([path.to_dict() for path in paths], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output / "refinement_decisions.json").write_text(
        json.dumps([decision.to_dict() for decision in decisions], indent=2, sort_keys=True),
        encoding="utf-8",
    )
    protected = {
        "protected_components": sorted({decision.node_id for decision in decisions}),
        "evidence_status": "derived_conditional_protection_candidates",
        "warning": "These are conservative keep candidates, not independently validated guarantees.",
    }
    (output / "protected_components.json").write_text(
        json.dumps(protected, indent=2, sort_keys=True), encoding="utf-8"
    )
    with (output / "dependency_edges.csv").open("w", newline="", encoding="utf-8") as stream:
        rows = [edge.to_dict() for edge in graph.edges]
        fields = list(rows[0]) if rows else ["source", "target", "metric"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metric", default="evaluator_quality")
    parser.add_argument("--floor", type=float, default=0.0)
    parser.add_argument("--beam-width", type=int, default=8)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--top-paths", type=int, default=20)
    parser.add_argument("--refinement-threshold", type=float, default=0.6)
    args = parser.parse_args()

    graph = build_dependency_graph(args.database, args.metric, args.floor)
    paths = rank_candidate_paths(graph, args.beam_width, args.max_depth, args.top_paths)
    decisions = refinement_decisions(graph, paths, args.refinement_threshold)
    export_analysis(graph, paths, decisions, args.output)
    print("nodes", len(graph.nodes), "edges", len(graph.edges), "paths", len(paths), flush=True)
    print("refinement decisions", len(decisions), "output", args.output, flush=True)


if __name__ == "__main__":
    main()
