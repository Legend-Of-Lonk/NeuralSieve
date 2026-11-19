from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Any, Callable

@dataclass
class LoadedModel:
    predict: Callable[[Any], Any]
    framework: str | None = None
    device: str | None = None
    model_name: str | None = None
    checkpoint: str | None = None
    source_project_path: str | None = None
    parameter_count: int | None = None
    metadata: dict | None = None
    model: Any = None
    def __call__(self, model_input): return self.predict(model_input)
    def to_dict(self): return asdict(self) | {"predict": None, "model": None}

class ModelLoader(ABC):
    name = "model_loader"
    @abstractmethod
    def load(self, project_spec, checkpoint=None, **options) -> LoadedModel: raise NotImplementedError

class LoaderRegistry:
    def __init__(self): self._loaders = {}
    def register(self, loader): self._loaders[loader.name] = loader; return loader
    def get(self, name):
        if name not in self._loaders: raise KeyError(f"unknown model loader: {name}")
        return self._loaders[name]
    def names(self): return tuple(sorted(self._loaders))
