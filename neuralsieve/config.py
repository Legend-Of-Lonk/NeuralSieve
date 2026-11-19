from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class ExternalProjectSpec:
    path: str
    module: str | None = None
    factory: str | None = None
    checkpoint: str | None = None
    adapter_module: str | None = None
    def __post_init__(self):
        if not Path(self.path).is_absolute(): raise ValueError("external project path must be absolute")
    def to_dict(self): return asdict(self)

@dataclass
class NeuralSieveConfig:
    external_projects: dict[str, ExternalProjectSpec] = field(default_factory=dict)
    search: dict[str, Any] = field(default_factory=dict)
    teacher: dict[str, Any] = field(default_factory=dict)
    @classmethod
    def from_dict(cls, data):
        projects = {name: ExternalProjectSpec(**values) for name, values in data.get("external_projects", {}).items()}
        return cls(projects, data.get("search", {}), data.get("teacher", {}))
    def to_dict(self): return {"external_projects": {name: value.to_dict() for name, value in self.external_projects.items()}, "search": self.search, "teacher": self.teacher}
