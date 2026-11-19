import json
import tempfile
import unittest
from neuralsieve import *
from neuralsieve.transforms import Grayscale, Resize

class EqualEvaluator(Evaluator):
    def evaluate(self, references, candidates, samples): return {"quality": 1.0 if references == candidates else 0.0}

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.spec = InputSpec("image", "spatial", "continuous", (2, 2, 3), "float32", 3)
        self.sample = [[[1, 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 1, 1]]]
        self.task = Task("test", lambda sample: sample, [self.sample], CallableInputAdapter(lambda x: x), CallableOutputAdapter(lambda x: x), self.spec, OutputSpec("global", "continuous"))
    def test_specs_and_transform_application(self):
        self.assertEqual(self.spec.to_dict()["modality"], "image")
        self.assertTrue(Resize(1).compatible(self.spec))
        self.assertEqual(len(Resize(1).apply(self.sample)), 1)
        self.assertEqual(len(Grayscale().apply(self.sample)[0][0]), 1)
    def test_requirements(self):
        self.assertTrue(Minimum("x", 1).check({"x": 1}, {})[0])
        self.assertTrue(Maximum("x", 1).check({"x": 1}, {})[0])
        self.assertTrue(RelativeRetention("x", .9).check({"x": .9}, {"x": 1})[0])
    def test_runner_serialization_and_failure(self):
        class Identity(Resize):
            def apply(self, sample): return sample
        class Bad(Resize):
            def apply(self, sample): raise RuntimeError("intentional")
        with tempfile.NamedTemporaryFile() as stream:
            baseline, records = ExperimentRunner(self.task, EqualEvaluator(), [Minimum("quality", 1)], seed=1, result_path=stream.name).run([Identity(1), Bad(1)])
            self.assertEqual(baseline["quality"], 1); self.assertTrue(records[0].passed); self.assertFalse(records[1].passed); self.assertIn("intentional", records[1].error)
            stream.seek(0); self.assertEqual(len(stream.readlines()), 2); json.loads(stream.readline() or "{}")

if __name__ == "__main__": unittest.main()
