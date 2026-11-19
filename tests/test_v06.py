import tempfile
import unittest
from neuralsieve import (CandidateConfiguration, ConfigurationEncoder, ExperimentStore, NoveltySearch, RandomSearch,
                         StrategyMixer, TransformPipeline, cost_savings, evaluate_profile, global_pareto,
                         normalize_cost_record, novelty_score)
from neuralsieve.transforms import Resize

class V06Tests(unittest.TestCase):
    def setUp(self):
        self.candidates = [CandidateConfiguration((Resize(size),), ()) for size in (64, 48, 32)]
    def test_candidate_hash_and_store_reuse(self):
        self.assertEqual(self.candidates[0].canonical_hash(), CandidateConfiguration((Resize(64),), ()).canonical_hash())
        with tempfile.NamedTemporaryFile(suffix=".sqlite3") as file:
            store = ExperimentStore(file.name); record = {"experiment_id":"a","configuration_hash":self.candidates[0].canonical_hash(),"task_identifier":"toy","metrics":{"quality":.9},"costs":{"input_bits":100},"candidate_metrics":{"quality":.9}}
            store.add(record, self.candidates[0].to_dict()); store.add(record, self.candidates[0].to_dict()); self.assertEqual(len(store.all()), 1); self.assertEqual(store.get(self.candidates[0].canonical_hash())["metrics"]["quality"], .9); store.close()
    def test_profiles_envelopes_savings_and_global_frontier(self):
        record = {"metrics":{"quality_mean":.9,"quality_worst":.8},"costs":{"bits":50}}
        self.assertTrue(evaluate_profile(record, {"quality":{"mean_min":.85,"worst_min":.75}})["passed"])
        self.assertEqual(cost_savings({"bits":25},{"bits":100})["bits"]["fraction_saved"], .75)
        self.assertEqual(len(global_pareto([{"metrics":{"quality":.9},"costs":{"bits":100}}, {"metrics":{"quality":.8},"costs":{"bits":50}}], ("quality",), ("bits",))), 2)
    def test_random_novelty_encoder(self):
        random = RandomSearch(self.candidates, 2, seed=7).generate(); self.assertEqual(len(random), 2); self.assertEqual(len({item.canonical_hash() for item in random}), 2)
        novel = NoveltySearch(self.candidates, 2).generate(); self.assertEqual(len(novel), 2); self.assertGreaterEqual(novelty_score(novel[0], self.candidates), 0)
        self.assertTrue(ConfigurationEncoder().encode(self.candidates[0]))
        self.assertEqual(ConfigurationEncoder().encode(self.candidates[0]), ConfigurationEncoder().encode(self.candidates[0]))

    def test_scoped_cost_normalization_and_migration(self):
        normalized = normalize_cost_record({"estimated_input_bits": 100, "estimated_output_bits": 400}, 4)
        self.assertEqual(normalized["input_bits_per_sample"], 100)
        self.assertEqual(normalized["output_bits_per_sample"], 100)
        self.assertEqual(normalized["combined_bits_per_sample"], 200)
        with tempfile.NamedTemporaryFile(suffix=".sqlite3") as file:
            store = ExperimentStore(file.name)
            store.add({"configuration_hash":"legacy", "configuration":{}, "costs":{"estimated_input_bits":100,"estimated_output_bits":400}, "metadata":{"sample_count":4}})
            self.assertEqual(store.normalize_existing(), {"corrected": 0, "unknown": 0})
            row = store.get("legacy")
            self.assertEqual(row["normalized_cost_record"]["combined_bits_per_sample"], 200)
            self.assertEqual(row["original_cost_record"]["estimated_output_bits"], 400)
            store.close()

    def test_strategy_mixer(self):
        mixer = StrategyMixer({"random": RandomSearch(self.candidates, 3, seed=2)}, {"random": 1.0}, 2)
        selected = mixer.generate()
        self.assertEqual(len(selected), 2)

if __name__ == "__main__": unittest.main()
