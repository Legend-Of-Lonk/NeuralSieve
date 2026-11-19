"""Evaluator for the ImageNet dog-superclass capability."""
import numpy as np


class DogRecognitionEvaluator:
    version = 'imagenet_dog_superclass_v1'

    def __init__(self, dog_classes=None, threshold=0.5):
        self.dog_classes = set(dog_classes or range(151, 269))
        self.threshold = float(threshold)

    def _dog_probability(self, output):
        if hasattr(output, 'detach'):
            output = output.detach().cpu().numpy()
        scores = np.asarray(output, dtype=float).reshape(-1)
        shifted = scores - np.max(scores)
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        return float(probabilities[list(self.dog_classes)].sum())

    def evaluate(self, references, candidates, samples):
        if not (len(references) == len(candidates) == len(samples)):
            raise ValueError('references, candidates, and samples must have equal length')
        actual = np.asarray([int(sample['label']) in self.dog_classes for sample in samples], dtype=bool)
        reference_scores = np.asarray([self._dog_probability(x) for x in references])
        candidate_scores = np.asarray([self._dog_probability(x) for x in candidates])
        predicted = candidate_scores >= self.threshold
        teacher_predicted = reference_scores >= self.threshold
        tp = int(np.sum(predicted & actual)); fp = int(np.sum(predicted & ~actual))
        fn = int(np.sum(~predicted & actual)); tn = int(np.sum(~predicted & ~actual))
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        return {
            'evaluator_version': self.version, 'dog_class_count': len(self.dog_classes),
            'threshold': self.threshold, 'image_count': len(samples),
            'dog_positive_count': int(actual.sum()), 'non_dog_count': int((~actual).sum()),
            'dog_accuracy': float(np.mean(predicted == actual)), 'dog_precision': float(precision),
            'dog_recall': float(recall), 'dog_f1': float(f1),
            'dog_false_positive_rate': float(fp / max(fp + tn, 1)),
            'dog_false_negative_count': fn, 'dog_score_mean': float(candidate_scores.mean()),
            'non_dog_score_mean': float(candidate_scores[~actual].mean()) if np.any(~actual) else 0.0,
            'teacher_agreement': float(np.mean(predicted == teacher_predicted)),
            'evaluator_quality': float(f1),
        }
