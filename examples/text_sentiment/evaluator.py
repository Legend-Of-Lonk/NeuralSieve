"""User-owned evaluator for the text sentiment task."""

from collections import Counter


class SentimentEvaluator:
    """Evaluate only binary sentiment behavior defined by the researcher."""

    @staticmethod
    def _label(output):
        if isinstance(output, dict):
            if "label" in output:
                return int(output["label"])
            output = output.get("logits", output.get("scores", output))
        if hasattr(output, "argmax"):
            return int(output.argmax().item())
        return int(output)

    @staticmethod
    def _f1(precision, recall):
        return 2 * precision * recall / max(precision + recall, 1e-12)

    def evaluate(self, references, candidates, samples):
        if not (len(references) == len(candidates) == len(samples)):
            raise ValueError("references, candidates, and samples must have equal length")
        actual = [int(sample["label"]) for sample in samples]
        teacher = [self._label(output) for output in references]
        predicted = [self._label(output) for output in candidates]
        per_class = {}
        for label in (0, 1):
            tp = sum(a == label and p == label for a, p in zip(actual, predicted))
            fp = sum(a != label and p == label for a, p in zip(actual, predicted))
            fn = sum(a == label and p != label for a, p in zip(actual, predicted))
            support = sum(a == label for a in actual)
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            per_class[str(label)] = {"precision": precision, "recall": recall, "f1": self._f1(precision, recall), "support": support}
        accuracy = sum(a == p for a, p in zip(actual, predicted)) / max(len(actual), 1)
        balanced_accuracy = sum(per_class[str(label)]["recall"] for label in (0, 1)) / 2
        matrix = [[sum(a == row and p == col for a, p in zip(actual, predicted)) for col in (0, 1)] for row in (0, 1)]
        subset_metrics = {}
        for subset in ("negation", "intensifier", "mixed"):
            indices = [i for i, sample in enumerate(samples) if subset in sample.get("tags", [])]
            if indices:
                subset_metrics[subset] = {"sample_count": len(indices), "accuracy": sum(actual[i] == predicted[i] for i in indices) / len(indices), "teacher_agreement": sum(teacher[i] == predicted[i] for i in indices) / len(indices)}
        return {"sample_count": len(actual), "accuracy": accuracy, "balanced_accuracy": balanced_accuracy, "macro_f1": sum(per_class[str(label)]["f1"] for label in (0, 1)) / 2, "positive_precision": per_class["1"]["precision"], "positive_recall": per_class["1"]["recall"], "negative_precision": per_class["0"]["precision"], "negative_recall": per_class["0"]["recall"], "per_class": per_class, "confusion_matrix": matrix, "teacher_agreement": sum(t == p for t, p in zip(teacher, predicted)) / max(len(actual), 1), "prediction_counts": dict(Counter(predicted)), "subset_metrics": subset_metrics, "per_example": [{"index": i, "label": actual[i], "teacher": teacher[i], "candidate": predicted[i], "correct": actual[i] == predicted[i]} for i in range(len(actual))], "evaluator_quality": sum(per_class[str(label)]["f1"] for label in (0, 1)) / 2}
