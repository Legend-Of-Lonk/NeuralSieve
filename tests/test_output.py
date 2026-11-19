import json
import tempfile
import unittest
from neuralsieve import CallableInputAdapter, CallableOutputAdapter, Evaluator, ExperimentRunner, InputSpec, Minimum, OutputFieldSpec, OutputSpec, Task, estimate_representation_bits
from neuralsieve.transforms import DropField, QuantizeField, RoundField, SpatialDownsampleField

class OutputEvaluator(Evaluator):
    def evaluate(self, references, candidates, samples):
        def score(field):
            return 0.0 if field not in candidates[0] else 1.0
        return {"a_ok": score("a"), "b_ok": score("b")}

class OutputTests(unittest.TestCase):
    def setUp(self):
        self.spec = OutputSpec("structured", "continuous", fields={
            "a": OutputFieldSpec("global", "continuous", dtype="float32"),
            "b": OutputFieldSpec("spatial", "continuous", shape=(2, 2), dtype="float32"),
        })
        self.output = {"a": 0.932817, "b": [[1.0, 0.0], [0.0, 1.0]]}
    def test_compound_spec_serialization_and_cost(self):
        data = self.spec.to_dict()
        self.assertEqual(data["fields"]["a"]["structure"], "global")
        self.assertEqual(estimate_representation_bits(self.output, self.spec), 160)
    def test_output_transforms_and_compatibility(self):
        self.assertEqual(DropField("a").apply(self.output), {"b": self.output["b"]})
        quantized = QuantizeField("a", 4).apply(self.output)
        self.assertEqual(quantized["a"], round(self.output["a"] * 15) / 15)
        self.assertEqual(RoundField("a", 2).apply(self.output)["a"], .93)
        downsampled = SpatialDownsampleField("b", 2).apply(self.output)
        self.assertEqual(downsampled["b"], [[.5]])
        self.assertTrue(SpatialDownsampleField("b", 2).compatible(self.spec))
        self.assertFalse(SpatialDownsampleField("a", 2).compatible(self.spec))
    def test_output_runner_missing_field_and_serialization(self):
        task = Task("output_test", lambda x: self.output, [0], CallableInputAdapter(lambda x: x), CallableOutputAdapter(lambda x: x), InputSpec("scalar", "global", "continuous"), self.spec)
        with tempfile.NamedTemporaryFile() as stream:
            baseline, records = ExperimentRunner(task, OutputEvaluator(), [Minimum("a_ok", 1), Minimum("b_ok", 1)], result_path=stream.name).run_output_experiments([DropField("a"), QuantizeField("a", 8), SpatialDownsampleField("a", 2)])
            self.assertEqual(baseline, {"a_ok": 1.0, "b_ok": 1.0})
            self.assertFalse(records[0].passed)
            self.assertEqual(records[0].transform_domain, "output")
            self.assertTrue(records[1].passed)
            self.assertEqual(records[2].incompatibility_reason, "transform is incompatible with OutputSpec")
            stream.seek(0)
            rows = [json.loads(line) for line in stream]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["schema_version"], "0.2")

if __name__ == "__main__": unittest.main()
