import json
import tempfile
import unittest
from neuralsieve import *
from neuralsieve.transforms import DropField, Quantize, QuantizeField, Resize

class V03Evaluator(Evaluator):
    def evaluate(self, references, candidates, samples):
        return {"quality": 1.0 if references == candidates else 0.0}

class V03Tests(unittest.TestCase):
    def setUp(self):
        self.output_spec = OutputSpec("structured", "continuous", fields={"a": OutputFieldSpec("global", "continuous", dtype="float32")})
        self.task = Task("v03", lambda x: {"a": x}, [1], CallableInputAdapter(lambda x: x), CallableOutputAdapter(lambda x: x), InputSpec("image", "spatial", "continuous", (4, 4, 3), "float32", 3), self.output_spec)
    def test_pipeline_order_hash_and_deduplication(self):
        one = TransformPipeline((Resize(2),), (QuantizeField("a", 4),))
        two = TransformPipeline((Resize(2),), (QuantizeField("a", 4),))
        self.assertEqual(one.canonical_hash(), two.canonical_hash())
        self.assertEqual([entry["domain"] for entry in one.to_dict()["transforms"]], ["input", "output"])
        self.assertEqual(len(list(ExhaustiveSearch([(Resize(2),), (Resize(2),)], [()]).generate())), 1)
        duplicate = TransformPipeline((Resize(2), Resize(1)), ())
        self.assertFalse(duplicate.validate(self.task.input_spec, self.output_spec)[0])
    def test_input_cost_and_joint_execution_cache(self):
        self.assertEqual(estimate_input_bits(self.task.input_spec, [Resize(2), Quantize(2)]), 24)
        with tempfile.NamedTemporaryFile() as stream:
            runner = ExperimentRunner(self.task, V03Evaluator(), [Minimum("quality", 1)], result_path=stream.name)
            pipeline = TransformPipeline((), ())
            baseline, records = runner.run_joint_experiments([pipeline, pipeline], search_strategy="exhaustive")
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0].passed)
            self.assertEqual(records[0].cost_vector["estimated_input_bits"], 1536)
            self.assertEqual(records[0].search_strategy, "exhaustive")
    def test_exhaustive_greedy_and_pareto(self):
        exhaustive = ExhaustiveSearch([(), (Resize(2),)], [(), (QuantizeField("a", 4),)])
        candidates = list(exhaustive.generate())
        self.assertEqual(len(candidates), 4)
        runner = ExperimentRunner(self.task, V03Evaluator(), [Minimum("quality", 1)])
        _, records = exhaustive.run(runner)
        self.assertTrue(pareto_frontier(records))
        self.assertIsNone(select_best(records))
        self.assertIsNotNone(select_best(records, lambda cost: cost["estimated_output_bits"]))
        _, greedy_records = GreedySearch([TransformPipeline((), (QuantizeField("a", 4),))]).run(runner)
        self.assertTrue(greedy_records)
    def test_external_project_config(self):
        config = NeuralSieveConfig.from_dict({"external_projects": {"demo": {"path": "/tmp/demo", "module": "pkg", "factory": "load"}}, "search": {"strategy": "exhaustive"}})
        self.assertEqual(config.external_projects["demo"].path, "/tmp/demo")
        self.assertEqual(config.to_dict()["search"]["strategy"], "exhaustive")
        with self.assertRaises(ValueError): ExternalProjectSpec("relative/path")

if __name__ == "__main__": unittest.main()
