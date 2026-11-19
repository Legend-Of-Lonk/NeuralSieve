import math
import random
import hashlib
from .candidate import CandidateConfiguration

def configuration_distance(a, b):
    aa, bb = a.to_dict(), b.to_dict(); distance = 0.0
    for key in ("input_transforms", "output_transforms"):
        left, right = aa[key], bb[key]; distance += abs(len(left)-len(right)) + sum(item != other for item, other in zip(left, right))
    left, right = set(aa["model_modifications"]), set(bb["model_modifications"]); distance += 1 - len(left & right) / max(len(left | right), 1)
    return float(distance)

def novelty_score(candidate, measured, k=5):
    if not measured: return float("inf")
    distances = sorted(configuration_distance(candidate, other) for other in measured); return sum(distances[:min(k, len(distances))]) / min(k, len(distances))

class RandomSearch:
    name = "random"
    def __init__(self, candidates, budget, seed=7): self.candidates, self.budget, self.random = list(candidates), budget, random.Random(seed)
    def generate(self, existing_hashes=()):
        pool = [candidate for candidate in self.candidates if candidate.canonical_hash() not in set(existing_hashes)]; self.random.shuffle(pool); return pool[:self.budget]

class NoveltySearch(RandomSearch):
    name = "novelty"
    def generate(self, existing=()):
        pool = list(self.candidates); measured = list(existing); selected = []
        while pool and len(selected) < self.budget:
            candidate = max(pool, key=lambda item: novelty_score(item, measured + selected)); selected.append(candidate); pool.remove(candidate)
        return selected

class StrategyMixer:
    """Allocate one shared budget across candidate generators."""
    def __init__(self, strategies, allocations, total_budget, seed=7):
        self.strategies = strategies
        self.allocations = allocations
        self.total_budget = total_budget
        self.seed = seed

    def generate(self, existing_hashes=(), existing_configurations=()):
        used = set(existing_hashes)
        result = []
        for name, strategy in self.strategies.items():
            share = self.allocations.get(name, 0.0)
            budget = max(0, int(round(self.total_budget * share)))
            if not budget:
                continue
            if isinstance(strategy, NoveltySearch):
                batch = strategy.generate(existing_configurations + tuple(result))
            else:
                batch = strategy.generate(used)
            for candidate in batch[:budget]:
                digest = candidate.canonical_hash()
                if digest not in used:
                    used.add(digest)
                    result.append(candidate)
        return result[:self.total_budget]

class ConfigurationEncoder:
    def encode(self, candidate):
        values = [len(candidate.input_transforms), len(candidate.output_transforms), len(candidate.model_modifications)]
        for transform in candidate.input_transforms + candidate.output_transforms:
            stable_name = int.from_bytes(hashlib.sha256(transform.name.encode()).digest()[:4], "big") % 10000
            values.extend([stable_name, *[float(value) for value in transform.parameters.values() if isinstance(value, (int, float))]])
        return values

class SurrogateModel:
    def __init__(self, encoder=None): self.encoder = encoder or ConfigurationEncoder(); self.models = {}; self.enabled = False; self.train_size = 0
    def fit(self, candidates, measurements, metric_names):
        try:
            from sklearn.ensemble import ExtraTreesRegressor
        except ImportError: self.enabled = False; return {"enabled": False, "reason": "scikit-learn unavailable"}
        if len(candidates) < 5: self.enabled = False; return {"enabled": False, "reason": "too few experiments"}
        x = [self.encoder.encode(candidate) for candidate in candidates]; width = max(map(len, x)); x = [row + [0.0] * (width-len(row)) for row in x]; self.models = {name: ExtraTreesRegressor(random_state=7, n_estimators=50).fit(x, [item[name] for item in measurements]) for name in metric_names}; self.enabled = True; self.train_size = len(candidates); return {"enabled": True, "train_size": len(candidates)}
    def predict(self, candidate):
        if not self.enabled: return {}
        row = self.encoder.encode(candidate); width = max(model.n_features_in_ for model in self.models.values()); row = row + [0.0] * (width-len(row)); return {name: float(model.predict([row])[0]) for name, model in self.models.items()}

    def uncertainty(self, candidate):
        if not self.enabled:
            return {}
        row = self.encoder.encode(candidate)
        result = {}
        for name, model in self.models.items():
            width = model.n_features_in_
            padded = row + [0.0] * max(0, width - len(row))
            values = [float(tree.predict([padded])[0]) for tree in model.estimators_]
            result[name] = float((sum((value - sum(values) / len(values)) ** 2 for value in values) / len(values)) ** 0.5)
        return result

class SurrogateGuidedSearch(RandomSearch):
    """Rank a cheap candidate pool using predictions, uncertainty and novelty."""
    name = "surrogate_guided"
    def __init__(self, candidates, budget, measured_candidates=(), measurements=(), metric_names=(), seed=7,
                 exploitation_weight=1.0, uncertainty_weight=0.25, novelty_weight=0.25):
        super().__init__(candidates, budget, seed)
        self.measured_candidates = list(measured_candidates)
        self.measurements = list(measurements)
        self.metric_names = tuple(metric_names)
        self.weights = exploitation_weight, uncertainty_weight, novelty_weight

    def generate(self, existing_hashes=()):
        pool = [c for c in self.candidates if c.canonical_hash() not in set(existing_hashes)]
        if not pool:
            return []
        model = SurrogateModel()
        fit_rows = [row for row in self.measurements if all(name in row for name in self.metric_names)]
        status = model.fit(self.measured_candidates[:len(fit_rows)], fit_rows, self.metric_names)
        if not status.get("enabled"):
            return NoveltySearch(pool, self.budget, self.seed).generate(self.measured_candidates)
        scored = []
        for candidate in pool:
            prediction = model.predict(candidate); uncertainty = model.uncertainty(candidate)
            # Lower normalized error is better; the other targets are higher-is-better.
            signed = sum((-value if name == "normalized_error" else value) for name, value in prediction.items()) / max(len(prediction), 1)
            spread = sum(uncertainty.values()) / max(len(uncertainty), 1)
            novelty = novelty_score(candidate, self.measured_candidates)
            score = self.weights[0] * signed + self.weights[1] * spread + self.weights[2] * novelty
            scored.append((score, candidate))
        scored.sort(key=lambda item: item[0], reverse=True)
        selected = []
        # Greedy diversity: keep a candidate only when it is not identical to a
        # selected one; the novelty term already spreads the remaining choices.
        for _, candidate in scored:
            if candidate.canonical_hash() in {item.canonical_hash() for item in selected}: continue
            selected.append(candidate)
            if len(selected) >= self.budget: break
        return selected
