import tempfile
import unittest

from neuralsieve import (
    ExperimentStore,
    add_physical_candidate,
    build_dependency_graph,
    rank_candidate_paths,
    refinement_decisions,
)


def add_candidate(store, removed, quality, sample_count=10):
    before = 1000
    removed_count = len(removed) * 10
    add_physical_candidate(
        store,
        {
            "removed_components": list(removed),
            "parameter_count_before": before,
            "parameter_count_after": before - removed_count,
            "parameter_equivalent_removed": removed_count,
            "compression_fraction": removed_count / before,
            "evaluator_quality_score": quality,
            "metrics": {"evaluator_quality": quality},
            "physical_materialization": {},
        },
        task_identifier="toy",
        contract_id="toy_contract",
        sample_count=sample_count,
    )


class DependencyGraphTests(unittest.TestCase):
    def test_directed_edges_and_paths(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite3") as stream:
            store = ExperimentStore(stream.name)
            add_candidate(store, [], 1.0)
            add_candidate(store, ["model.layers[0]"], 0.9)
            add_candidate(store, ["model.layers[1]"], 0.8)
            add_candidate(store, ["model.layers[0]", "model.layers[1]"], 0.6)
            store.close()

            graph = build_dependency_graph(stream.name)
            self.assertEqual(len(graph.edges), 2)
            edge = next(
                item
                for item in graph.edges
                if item.source == "model.layers[1]"
                and item.target == "model.layers[0]"
            )
            self.assertAlmostEqual(edge.baseline_importance, 0.1)
            self.assertAlmostEqual(edge.conditional_importance, 0.2)
            self.assertAlmostEqual(edge.delta_importance, 0.1)
            self.assertTrue(edge.identifiable)
            self.assertTrue(rank_candidate_paths(graph))

    def test_floor_saturation_is_not_called_redundancy(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite3") as stream:
            store = ExperimentStore(stream.name)
            add_candidate(store, [], 1.0)
            add_candidate(store, ["model.layers[0]"], 0.0)
            add_candidate(store, ["model.layers[1]"], 0.8)
            add_candidate(store, ["model.layers[0]", "model.layers[1]"], 0.0)
            store.close()

            graph = build_dependency_graph(stream.name)
            saturated = next(
                edge
                for edge in graph.edges
                if edge.source == "model.layers[0]"
                and edge.target == "model.layers[1]"
            )
            self.assertTrue(saturated.saturated)
            self.assertFalse(saturated.identifiable)
            self.assertEqual(rank_candidate_paths(graph), [])

    def test_refinement_decisions_are_thresholded(self):
        with tempfile.NamedTemporaryFile(suffix=".sqlite3") as stream:
            store = ExperimentStore(stream.name)
            add_candidate(store, [], 1.0)
            add_candidate(store, ["model.layers[0]"], 0.1)
            add_candidate(store, ["model.layers[1]"], 0.95)
            add_candidate(store, ["model.layers[0]", "model.layers[1]"], 0.0)
            store.close()

            graph = build_dependency_graph(stream.name)
            decisions = refinement_decisions(graph, rank_candidate_paths(graph), threshold=0.1)
            self.assertTrue(decisions)
            self.assertEqual(decisions[0].node_id, "model.layers[0]")


if __name__ == "__main__":
    unittest.main()
