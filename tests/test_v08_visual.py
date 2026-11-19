import tempfile
import unittest
from pathlib import Path
import numpy as np

try:
    from examples.depth_real.visualize_v08 import save_output_comparison
    HAS_MPL=True
except ImportError:
    HAS_MPL=False

@unittest.skipUnless(HAS_MPL, "matplotlib is optional")
class V08VisualTests(unittest.TestCase):
    def test_comparison_artifacts_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            save_output_comparison(np.zeros((8,8,3),dtype=np.uint8), np.zeros((8,8)), np.ones((8,8)), directory)
            self.assertTrue(Path(directory, "comparison.png").exists())
            self.assertTrue(Path(directory, "comparison.svg").exists())
            self.assertTrue(Path(directory, "index.html").exists())
            self.assertTrue(Path(directory, "absolute_difference.npy").exists())

if __name__ == "__main__": unittest.main()
