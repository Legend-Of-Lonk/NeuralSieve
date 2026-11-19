from dataclasses import dataclass
from typing import Any, Callable, Iterable
from .adapters import InputAdapter, OutputAdapter
from .specs import InputSpec, OutputSpec

@dataclass
class Task:
    identifier: str
    teacher: Callable[[Any], Any]
    samples: Iterable[Any]
    input_adapter: InputAdapter
    output_adapter: OutputAdapter
    input_spec: InputSpec
    output_spec: OutputSpec
