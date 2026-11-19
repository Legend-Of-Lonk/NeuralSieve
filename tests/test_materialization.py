import tempfile
import unittest

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from neuralsieve import DAV2BlockMaterializer


@unittest.skipUnless(torch is not None, "torch is required for materialization tests")
class MaterializationTests(unittest.TestCase):
    def test_dav2_block_materialization_is_physical_and_non_mutating(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.pretrained = nn.Module()
                self.pretrained.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])

        original = Toy()
        before_count = sum(parameter.numel() for parameter in original.parameters())
        materialized, result = DAV2BlockMaterializer().materialize(original, ["pretrained.blocks.1"], "toy")
        after_count = sum(parameter.numel() for parameter in materialized.parameters())
        self.assertEqual(len(original.pretrained.blocks), 3)
        self.assertEqual(len(materialized.pretrained.blocks), 2)
        self.assertEqual(result.physical_pruning_status, "physically_materialized")
        self.assertEqual(result.parameter_count_before, before_count)
        self.assertEqual(result.parameter_count_after, after_count)
        self.assertLess(after_count, before_count)

    def test_materialized_checkpoint_contains_provenance(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.pretrained = nn.Module()
                self.pretrained.blocks = nn.ModuleList([nn.Linear(2, 2)])

        model, result = DAV2BlockMaterializer().materialize(Toy(), [], "toy")
        with tempfile.NamedTemporaryFile(suffix=".pth") as file:
            path = DAV2BlockMaterializer().save(model, file.name, result.to_dict())
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertIn("state_dict", payload)
            self.assertEqual(payload["metadata"]["physical_pruning_status"], "physically_materialized")


if __name__ == "__main__":
    unittest.main()
