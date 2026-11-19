"""Small deterministic black-box benchmark for V0.6 search strategies."""
from neuralsieve import CandidateConfiguration, ExperimentStore, NoveltySearch, RandomSearch, global_pareto
from neuralsieve.transforms import Resize

def measure(candidate):
    width = candidate.input_transforms[0].width if candidate.input_transforms else 128
    bits = 32
    quality = max(0.0, 1.0 - abs(width - 56) / 120 - abs(bits - 4) / 40)
    return {"quality": quality, "ordinal": max(0.0, quality - .02)}, {"input_bits": width * width * 3 * bits, "output_bits": bits}

def main():
    candidates = [CandidateConfiguration((Resize(width),), ()) for width in range(32, 129, 8)]
    candidates += [CandidateConfiguration((Resize(width),), ()) for width in (36, 44, 52, 60, 68)]
    store = ExperimentStore("results/v06_toy.sqlite3")
    for candidate in candidates:
        metrics, costs = measure(candidate); store.add({"experiment_id": candidate.canonical_hash(), "configuration_hash": candidate.canonical_hash(), "schema_version": "0.6", "task_identifier": "v06_toy", "metrics": metrics, "costs": costs, "configuration": candidate.to_dict()})
    random = RandomSearch(candidates, 5, seed=7).generate(); novelty = NoveltySearch(candidates, 5).generate(); records = store.all(); frontier = global_pareto(records, ("quality", "ordinal"), ("input_bits", "output_bits"))
    print("V0.6 TOY SEARCH\nTotal measured:", len(records)); print("Random batch:", [item.canonical_hash() for item in random]); print("Novelty batch:", [item.canonical_hash() for item in novelty]); print("Global frontier:")
    for record in frontier: print(record["configuration_hash"], record["metrics"], record["costs"])
    store.close()

if __name__ == "__main__": main()
