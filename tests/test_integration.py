import tempfile
import unittest
from pathlib import Path
try:
    from PIL import Image
except ImportError:
    Image = None
from neuralsieve import CallableInputAdapter, CallableOutputAdapter, Evaluator, ExperimentRunner, InputSpec, Minimum, OutputFieldSpec, OutputSpec, Task
from neuralsieve.config import ExternalProjectSpec
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2OutputAdapter, DAV2Loader, LoadedModel, default_registry

class IntegrationTests(unittest.TestCase):
    def test_loader_registry_and_path_errors(self):
        self.assertIn("dav2", default_registry.names())
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"; project.mkdir()
            with self.assertRaises(FileNotFoundError): DAV2Loader().load(ExternalProjectSpec(str(project)), Path(directory) / "missing.pth")
        with self.assertRaises(ValueError): ExternalProjectSpec("relative/project")
    @unittest.skipUnless(Image is not None, "Pillow is optional for image-folder integration tests")
    def test_dataset_and_adapters(self):
        with tempfile.TemporaryDirectory() as directory:
            Image.new("RGB", (4, 3), (10, 20, 30)).save(Path(directory) / "sample.png")
            dataset = ImageFolderDataset(directory); item = next(iter(dataset))
            self.assertEqual(item["image"].size, (4, 3)); self.assertEqual(DAV2OutputAdapter().adapt([[1]])["depth"], [[1]])
    def test_depth_evaluator_and_mocked_model_pipeline(self):
        import numpy as np
        reference = [{"depth": np.arange(16, dtype=float).reshape(4, 4)}]
        metrics = DepthPreservationEvaluator().evaluate(reference, reference, [0])
        self.assertAlmostEqual(metrics["correlation_preservation"], 1.0); self.assertAlmostEqual(metrics["gradient_preservation"], 1.0); self.assertAlmostEqual(metrics["normalized_error"], 0.0)
        model = LoadedModel(lambda value: {"depth": np.asarray(value)}, framework="mock", device="cpu")
        spec = OutputSpec("structured", "continuous", fields={"depth": OutputFieldSpec("spatial", "continuous", dtype="float32")})
        task = Task("mock_depth", model, [np.ones((2, 2))], CallableInputAdapter(lambda x: x), CallableOutputAdapter(lambda x: x), InputSpec("image", "spatial", "continuous"), spec)
        class Always(Evaluator):
            def evaluate(self, references, candidates, samples): return {"ok": 1.0}
        baseline, records = ExperimentRunner(task, Always(), [Minimum("ok", 1)]).run_output_experiments([])
        self.assertEqual(baseline, {"ok": 1.0}); self.assertEqual(records, [])

if __name__ == "__main__": unittest.main()
