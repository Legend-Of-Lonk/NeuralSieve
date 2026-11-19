import unittest
from neuralsieve import DatasetRequirement, InputSpec, OutputFieldSpec, OutputSpec, TaskContract, TransformPipeline, build_local_cross_product, compression_ratios
from neuralsieve.transforms import QuantizeField, Resize, SpatialResizeField

class FakeRecord:
    def __init__(self, pipeline, passed): self.pipeline = pipeline; self.passed = passed; self.transform = pipeline.get("transforms", [{}])[0] if pipeline.get("transforms") else {}

class V05Tests(unittest.TestCase):
    def test_contract_cost_and_dataset_requirements(self):
        requirement = DatasetRequirement("quality", mean_min=.9, worst_min=.8)
        self.assertTrue(requirement.check({"quality_mean": .95, "quality_worst": .81}, {})[0])
        self.assertEqual(compression_ratios(100, 25, 200, 50)["combined_ratio"], 4)
        contract = TaskContract("relaxed", {"resolution": [64,64]}, {"resolution": [12,12], "bits": 2}, {}, {}, {})
        self.assertEqual(contract.to_dict()["evaluator_profile"], "relaxed")
    def test_local_cross_product_and_direct_resolution(self):
        inputs = [FakeRecord({"transforms":[{"domain":"input","name":"resize","parameters":{"width": value}}]}, value >= 56) for value in (64,60,56,52,48)]
        outputs = [FakeRecord({"transforms":[{"domain":"output","name":"spatial_resize_field","parameters":{"width": value}}]}, value >= 12) for value in (24,18,12,9,6)]
        config = {"representation_search":{"output_resolution":{"values":["original",[24,24],[18,18],[12,12],[9,9],[6,6]]},"output_bits":{"values":[32,4,2,1]}}, "joint_search":{"input_neighbor_count":3,"output_resolution_neighbor_count":3,"output_precision_neighbor_count":2,"max_candidates":20,"include_baseline_neighbors":True}}
        candidates, info = build_local_cross_product(inputs, outputs, config)
        self.assertLessEqual(len(candidates), 20); self.assertTrue(info["candidate_count"]); self.assertTrue(all(isinstance(candidate, TransformPipeline) for candidate in candidates))
        self.assertTrue(SpatialResizeField("depth", 12).to_dict())

if __name__ == "__main__": unittest.main()
