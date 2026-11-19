import math

def _flat(value):
    if hasattr(value, "reshape"): return value.astype("float64").reshape(-1)
    return [float(item) for row in value for item in (row if isinstance(row, list) else [row])]

def _corr(a, b):
    if len(a) != len(b) or len(a) == 0: return 0.0
    am, bm = sum(a)/len(a), sum(b)/len(b); av = sum((x-am)**2 for x in a); bv = sum((y-bm)**2 for y in b)
    return 0.0 if av <= 1e-12 or bv <= 1e-12 else sum((x-am)*(y-bm) for x,y in zip(a,b))/math.sqrt(av*bv)

class DepthPreservationEvaluator:
    """Evaluator for relative-depth-like maps; retains the legacy gradient score."""
    reconstruction = "resize"
    def __init__(self, reconstruction="resize", epsilon=1e-8, edge_tolerance=2, edge_percentile=90, ordinal_pairs=2000, ordinal_margin=0.01, ordinal_seed=0, gradient_scales=(1, 2, 4)):
        self.reconstruction, self.epsilon, self.edge_tolerance = reconstruction, epsilon, edge_tolerance
        self.edge_percentile, self.ordinal_pairs, self.ordinal_margin, self.ordinal_seed = edge_percentile, ordinal_pairs, ordinal_margin, ordinal_seed
        self.gradient_scales = tuple(gradient_scales)
    def evaluate(self, references, candidates, samples):
        per_image = []
        for reference, candidate in zip(references, candidates):
            ref, cand = self._aligned(reference["depth"], candidate["depth"]); per_image.append(self._metrics(ref, cand))
        if not per_image: return {}
        result = {}
        for key in per_image[0]:
            values = [float(item[key]) for item in per_image]; ordered = sorted(values); mean = sum(values) / len(values); median = ordered[len(values)//2] if len(values) % 2 else (ordered[len(values)//2-1] + ordered[len(values)//2]) / 2; std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
            worst = max(values) if "error" in key else min(values)
            result[f"{key}_mean"], result[f"{key}_median"], result[f"{key}_std"], result[f"{key}_worst"] = mean, median, std, worst; result[key] = mean
        result["informative_pairs"] = sum(int(item["informative_pairs"]) for item in per_image); result["image_count"] = len(per_image)
        return result
    def _aligned(self, reference, candidate):
        import numpy as np
        ref, cand = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
        if cand.shape != ref.shape: cand = self._resize(cand, ref.shape)
        return ref, cand
    def _metrics(self, ref, cand):
        import numpy as np
        r, c = _flat(ref), _flat(cand); scale = sum(abs(x) for x in r) / max(len(r), 1) + self.epsilon
        rgx, rgy = np.gradient(ref); cgx, cgy = np.gradient(cand); rmag, cmag = np.hypot(rgx, rgy), np.hypot(cgx, cgy)
        precision, recall, f1 = self._tolerant_edges(rmag, cmag); ordinal, pairs = self._ordinal(ref, cand)
        multi = [self._gradient_magnitude_correlation(ref, cand, factor) for factor in self.gradient_scales]
        values = {"correlation_preservation": _corr(r, c), "normalized_error": sum(abs(x-y) for x,y in zip(r,c)) / len(r) / scale, "gradient_preservation": max(0.0, 1.0 - float(np.mean(abs(rmag-cmag))) / (float(np.mean(rmag)) + self.epsilon)), "gradient_magnitude_correlation": self._gradient_magnitude_correlation(ref, cand, 1), "edge_precision": precision, "edge_recall": recall, "edge_f1": f1, "ordinal_preservation": ordinal, "informative_pairs": pairs}
        values.update({f"gradient_magnitude_correlation_scale_{factor}": value for factor, value in zip(self.gradient_scales, multi)}); values["multi_scale_gradient_correlation"] = sum(multi) / len(multi); return values
    def _resize(self, image, shape):
        try:
            import cv2
            return cv2.resize(image, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        except ImportError:
            import numpy as np
            y = np.linspace(0, image.shape[0] - 1, shape[0]).astype(int); x = np.linspace(0, image.shape[1] - 1, shape[1]).astype(int); return image[np.ix_(y, x)]
    def _gradient_magnitude_correlation(self, reference, candidate, factor):
        import numpy as np
        if factor > 1: reference, candidate = self._smooth_reduce(reference, factor), self._smooth_reduce(candidate, factor)
        rgx, rgy = np.gradient(reference); cgx, cgy = np.gradient(candidate); return _corr(_flat(np.hypot(rgx, rgy)), _flat(np.hypot(cgx, cgy)))
    def _smooth_reduce(self, image, factor):
        height, width = image.shape[:2]; target = (max(2, height // factor), max(2, width // factor))
        try:
            import cv2
            return cv2.resize(image, (target[1], target[0]), interpolation=cv2.INTER_AREA)
        except ImportError:
            return self._resize(image, target)
    def _tolerant_edges(self, reference_magnitude, candidate_magnitude):
        import numpy as np
        reference_edges = reference_magnitude >= np.percentile(reference_magnitude, self.edge_percentile); candidate_edges = candidate_magnitude >= np.percentile(candidate_magnitude, self.edge_percentile); reference_near = self._dilate(reference_edges, self.edge_tolerance); candidate_near = self._dilate(candidate_edges, self.edge_tolerance)
        precision = float((candidate_edges & reference_near).sum()) / max(int(candidate_edges.sum()), 1); recall = float((reference_edges & candidate_near).sum()) / max(int(reference_edges.sum()), 1); return precision, recall, 2 * precision * recall / max(precision + recall, self.epsilon)
    def _dilate(self, mask, radius):
        import numpy as np
        result = np.zeros_like(mask, dtype=bool)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1): result[max(0,dy):mask.shape[0]+min(0,dy), max(0,dx):mask.shape[1]+min(0,dx)] |= mask[max(0,-dy):mask.shape[0]-max(0,dy), max(0,-dx):mask.shape[1]-max(0,dx)]
        return result
    def _ordinal(self, reference, candidate):
        import numpy as np
        ref, cand = reference.reshape(-1), candidate.reshape(-1); rng = np.random.default_rng(self.ordinal_seed); total = len(ref); count = min(self.ordinal_pairs, total * (total - 1) // 2); margin = self.ordinal_margin * (float(ref.max()) - float(ref.min()) + self.epsilon); correct = informative = 0
        for _ in range(count):
            i, j = rng.integers(0, total, 2)
            if i == j or abs(ref[i] - ref[j]) <= margin: continue
            informative += 1; correct += int((ref[i] - ref[j]) * (cand[i] - cand[j]) > 0)
        return (correct / informative if informative else 0.0), informative
