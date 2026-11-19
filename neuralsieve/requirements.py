from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping

class Requirement(ABC):
    @abstractmethod
    def check(self, metrics: Mapping[str, float], baseline: Mapping[str, float]) -> tuple[bool, float | None, str]: raise NotImplementedError

@dataclass(frozen=True)
class Minimum(Requirement):
    metric: str
    value: float
    def check(self, metrics, baseline):
        actual = metrics.get(self.metric)
        return actual is not None and actual >= self.value, actual, f"{self.metric} >= {self.value}"

@dataclass(frozen=True)
class Maximum(Requirement):
    metric: str
    value: float
    def check(self, metrics, baseline):
        actual = metrics.get(self.metric)
        return actual is not None and actual <= self.value, actual, f"{self.metric} <= {self.value}"

@dataclass(frozen=True)
class RelativeRetention(Requirement):
    metric: str
    retention: float
    def check(self, metrics, baseline):
        actual, base = metrics.get(self.metric), baseline.get(self.metric)
        threshold = None if base is None else self.retention * base
        return actual is not None and threshold is not None and actual >= threshold, actual, f"{self.metric} >= {self.retention} * baseline ({threshold})"

@dataclass(frozen=True)
class DatasetRequirement(Requirement):
    metric: str
    mean_min: float | None = None
    mean_max: float | None = None
    worst_min: float | None = None
    worst_max: float | None = None
    def check(self, metrics, baseline):
        checks = []
        if self.mean_min is not None: checks.append((metrics.get(f"{self.metric}_mean"), lambda value: value >= self.mean_min, f"{self.metric}_mean >= {self.mean_min}"))
        if self.mean_max is not None: checks.append((metrics.get(f"{self.metric}_mean"), lambda value: value <= self.mean_max, f"{self.metric}_mean <= {self.mean_max}"))
        if self.worst_min is not None: checks.append((metrics.get(f"{self.metric}_worst"), lambda value: value >= self.worst_min, f"{self.metric}_worst >= {self.worst_min}"))
        if self.worst_max is not None: checks.append((metrics.get(f"{self.metric}_worst"), lambda value: value <= self.worst_max, f"{self.metric}_worst <= {self.worst_max}"))
        passed = all(actual is not None and predicate(actual) for actual, predicate, _ in checks) if checks else False
        return passed, metrics.get(f"{self.metric}_mean"), "; ".join(description for _, _, description in checks)
