"""Architecture-agnostic model backend contracts."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path


@dataclass
class BackendCapabilities:
    runtime_ablation: bool = False
    physical_materialization: bool = False
    block_reduction: bool = False
    width_reduction: bool = False
    head_reduction: bool = False
    channel_reduction: bool = False
    metadata: dict = field(default_factory=dict)


class ModelBackend(ABC):
    """Adapter for one model family; no task semantics belong here.

    Backends may implement ``prepare_samples`` to perform CPU-side loading and
    preprocessing once before search begins, and ``predict_batch`` to submit
    prepared inputs to an accelerator in batches. The generic runner falls
    back to the existing one-sample ``predict`` path when these hooks are not
    available, so older backends remain compatible.
    """
    name = "backend"

    @abstractmethod
    def load(self, model_config):
        raise NotImplementedError

    @abstractmethod
    def discover_components(self, model):
        raise NotImplementedError

    @abstractmethod
    def materialize(self, model, component_ids):
        raise NotImplementedError

    def capabilities(self):
        return BackendCapabilities()

    def prepare_samples(self, samples, progress=None):
        """Optionally stage reusable input representations before inference."""
        return None

    def predict_batch(self, model, samples):
        """Default batch contract preserving the legacy prediction behavior."""
        return [self.predict(model, sample) for sample in samples]


class BackendRegistry:
    def __init__(self):
        self._backends = {}

    def register(self, backend):
        instance = backend() if isinstance(backend, type) else backend
        self._backends[instance.name] = instance
        return instance

    def get(self, name):
        if name not in self._backends:
            raise KeyError(f"unknown model backend: {name}; registered={sorted(self._backends)}")
        return self._backends[name]

    def names(self):
        return tuple(sorted(self._backends))


def load_user_object(spec):
    """Load ``module.py:Class`` or ``package.module:Class`` supplied by user."""
    module_name, object_name = spec.split(":", 1)
    if module_name.endswith(".py"):
        module_name = Path(module_name).with_suffix("").as_posix().replace("/", ".")
    module = import_module(module_name)
    return getattr(module, object_name)
