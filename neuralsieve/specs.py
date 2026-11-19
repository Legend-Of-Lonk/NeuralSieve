from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Tuple

@dataclass(frozen=True)
class InputSpec:
    modality: str
    structure: str
    values: str
    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    channels: Optional[int] = None
    metric: Optional[str] = None
    units: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    def to_dict(self): return asdict(self)

@dataclass(frozen=True)
class OutputFieldSpec:
    structure: str
    values: str
    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    channels: Optional[int] = None
    metric: Optional[str] = None
    units: Optional[str] = None
    optional: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    def to_dict(self): return asdict(self)

@dataclass(frozen=True)
class OutputSpec:
    structure: str
    values: str
    shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    channels: Optional[int] = None
    metric: Optional[str] = None
    units: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    fields: Optional[dict[str, OutputFieldSpec]] = None
    def to_dict(self): return asdict(self)
