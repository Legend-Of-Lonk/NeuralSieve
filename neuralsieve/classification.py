"""Task-aware classification evaluators."""
from __future__ import annotations
from typing import Any
import numpy as np


def _sample_label(sample: Any):
    if isinstance(sample, dict):
        for key in ("label", "class", "target", "y"):
            if key in sample:
                return sample[key]
    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        return sample[1]
    return None


def _as_scores(output: Any) -> np.ndarray:
    if isinstance(output, dict):
        for key in ("logits", "logit", "scores", "output"):
            if key in output:
                output = output[key]
                break
    if hasattr(output, "detach"):
        output = output.detach().cpu().numpy()
    return np.asarray(output, dtype=float).reshape(-1)


class SingleTargetClassificationEvaluator:
    """Evaluate one known class as the only retained capability."""

    def __init__(self, target_class: int, threshold: float = 0.5):
        self.target_class = int(target_class)
        self.threshold = float(threshold)

    def _target_probability(self, output: Any) -> float:
        scores = _as_scores(output)
        if self.target_class >= len(scores):
            raise ValueError(f"target class {self.target_class} is outside output width {len(scores)}")
        shifted = scores - np.max(scores)
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        return float(probabilities[self.target_class])

    def evaluate(self, references, candidates, samples):
        if not (len(references) == len(candidates) == len(samples)):
            raise ValueError("references, candidates, and samples must have equal length")
        labels = [_sample_label(sample) for sample in samples]
        if any(label is None for label in labels):
            raise ValueError("every sample needs a class label")
        actual = np.asarray([int(label) == self.target_class for label in labels], dtype=bool)
        reference_scores = np.asarray([self._target_probability(output) for output in references])
        candidate_scores = np.asarray([self._target_probability(output) for output in candidates])
        predicted = candidate_scores >= self.threshold
        teacher_predicted = reference_scores >= self.threshold
        tp = int(np.sum(predicted & actual)); fp = int(np.sum(predicted & ~actual))
        fn = int(np.sum(~predicted & actual)); tn = int(np.sum(~predicted & ~actual))
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        negative_mean = float(candidate_scores[~actual].mean()) if np.any(~actual) else 0.0
        return {"target_class": self.target_class, "threshold": self.threshold,
                "image_count": len(samples), "target_positive_count": int(actual.sum()),
                "target_negative_count": int((~actual).sum()), "target_accuracy": float(np.mean(predicted == actual)),
                "target_precision": float(precision), "target_recall": float(recall), "target_f1": float(f1),
                "target_false_positive_rate": float(fp / max(fp + tn, 1)), "target_false_positive_count": fp,
                "target_false_negative_count": fn, "target_score_mean": float(candidate_scores.mean()),
                "target_score_std": float(candidate_scores.std()), "non_target_score_mean": negative_mean,
                "non_target_suppression": float(1.0 - negative_mean),
                "teacher_target_score_mean": float(reference_scores.mean()),
                "teacher_agreement": float(np.mean(predicted == teacher_predicted)), "evaluator_quality": float(f1)}
