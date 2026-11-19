from abc import ABC, abstractmethod
from typing import Any
from ..specs import InputSpec

class Transform(ABC):
    name = "transform"
    def __init__(self, **parameters): self.parameters = parameters
    @abstractmethod
    def apply(self, sample: Any) -> Any: raise NotImplementedError
    def compatible(self, spec: InputSpec) -> bool: return True
    def to_dict(self): return {"name": self.name, "parameters": dict(self.parameters)}
