from abc import ABC, abstractmethod
from typing import Any, Callable

class InputAdapter(ABC):
    @abstractmethod
    def adapt(self, raw_sample: Any) -> Any: raise NotImplementedError

class OutputAdapter(ABC):
    @abstractmethod
    def adapt(self, raw_output: Any) -> Any: raise NotImplementedError

class CallableInputAdapter(InputAdapter):
    def __init__(self, function: Callable[[Any], Any]): self.function = function
    def adapt(self, raw_sample): return self.function(raw_sample)

class CallableOutputAdapter(OutputAdapter):
    def __init__(self, function: Callable[[Any], Any]): self.function = function
    def adapt(self, raw_output): return self.function(raw_output)
