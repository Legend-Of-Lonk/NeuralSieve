from abc import ABC, abstractmethod
from typing import Any

class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, reference_outputs: list[Any], candidate_outputs: list[Any], samples: list[Any]) -> dict[str, float]:
        raise NotImplementedError
