from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any
from ..specs import OutputFieldSpec, OutputSpec

class OutputTransform(ABC):
    name = "output_transform"
    def __init__(self, **parameters): self.parameters = parameters
    @abstractmethod
    def apply(self, structured_output: Any) -> Any: raise NotImplementedError
    @abstractmethod
    def compatible(self, spec: OutputSpec) -> bool: raise NotImplementedError
    def affected_fields(self): return []
    def to_dict(self): return {"name": self.name, "parameters": dict(self.parameters)}
    def output_spec(self, spec): return spec

def _field(spec, name): return (spec.fields or {}).get(name)
def _structured(spec): return bool(spec.fields) or spec.structure == "structured"

class DropField(OutputTransform):
    name = "drop_field"
    def __init__(self, field): self.field = field; super().__init__(field=field)
    def compatible(self, spec): return _structured(spec) and self.field in (spec.fields or {})
    def apply(self, structured_output):
        if not isinstance(structured_output, dict): raise TypeError("DropField requires a dictionary output")
        return {key: value for key, value in structured_output.items() if key != self.field}
    def affected_fields(self): return [self.field]
    def output_spec(self, spec):
        return replace(spec, fields={k: v for k, v in (spec.fields or {}).items() if k != self.field})

def _map_values(value, function):
    if hasattr(value, "__array__"):
        import numpy as np
        return np.vectorize(function)(value)
    if isinstance(value, (int, float)): return function(value)
    if isinstance(value, list): return [_map_values(item, function) for item in value]
    if isinstance(value, tuple): return tuple(_map_values(item, function) for item in value)
    raise TypeError("field value is not numeric")

class QuantizeField(OutputTransform):
    name = "quantize_field"
    def __init__(self, field, bits=8): self.field, self.bits = field, bits; super().__init__(field=field, bits=bits)
    def compatible(self, spec): return _field(spec, self.field) is not None and _field(spec, self.field).values in {"continuous", "numeric"}
    def apply(self, structured_output):
        if not isinstance(structured_output, dict): raise TypeError("QuantizeField requires a dictionary output")
        result = dict(structured_output); levels = 2 ** self.bits - 1
        result[self.field] = _map_values(result[self.field], lambda x: round(x * levels) / levels)
        return result
    def affected_fields(self): return [self.field]
    def output_spec(self, spec):
        fields = dict(spec.fields or {}); fields[self.field] = replace(fields[self.field], dtype=f"uint{self.bits}")
        return replace(spec, fields=fields)

class RoundField(OutputTransform):
    name = "round_field"
    def __init__(self, field, decimals=2): self.field, self.decimals = field, decimals; super().__init__(field=field, decimals=decimals)
    def compatible(self, spec): return _field(spec, self.field) is not None and _field(spec, self.field).values in {"continuous", "numeric"}
    def apply(self, structured_output):
        if not isinstance(structured_output, dict): raise TypeError("RoundField requires a dictionary output")
        result = dict(structured_output); result[self.field] = _map_values(result[self.field], lambda x: round(x, self.decimals)); return result
    def affected_fields(self): return [self.field]
    def output_spec(self, spec):
        fields = dict(spec.fields or {}); fields[self.field] = replace(fields[self.field], dtype=f"decimal{self.decimals}")
        return replace(spec, fields=fields)

def _downsample(value, factor, method):
    if hasattr(value, "shape"):
        import numpy as np
        height, width = value.shape[:2]; rows = []
        for y in range(0, height, factor):
            row = []
            for x in range(0, width, factor):
                block = value[y:min(y+factor,height), x:min(x+factor,width)]
                row.append(block.mean(axis=(0,1)) if method == "mean" else block[0,0])
            rows.append(row)
        return np.asarray(rows)
    if not isinstance(value, list) or not value or not isinstance(value[0], list): raise TypeError("spatial field must be a 2D list")
    height, width = len(value), len(value[0]); out = []
    for y in range(0, height, factor):
        row = []
        for x in range(0, width, factor):
            block = [value[yy][xx] for yy in range(y, min(y+factor, height)) for xx in range(x, min(x+factor, width))]
            row.append(sum(block) / len(block) if method == "mean" else block[0])
        out.append(row)
    return out

class SpatialDownsampleField(OutputTransform):
    name = "spatial_downsample_field"
    def __init__(self, field, factor=2, method="mean"):
        self.field, self.factor, self.method = field, factor, method; super().__init__(field=field, factor=factor, method=method)
    def compatible(self, spec): return _field(spec, self.field) is not None and _field(spec, self.field).structure == "spatial"
    def apply(self, structured_output):
        if not isinstance(structured_output, dict): raise TypeError("SpatialDownsampleField requires a dictionary output")
        result = dict(structured_output); result[self.field] = _downsample(result[self.field], self.factor, self.method); return result
    def affected_fields(self): return [self.field]
    def output_spec(self, spec):
        fields = dict(spec.fields or {}); old = fields[self.field]
        shape = tuple(max(1, dimension // self.factor) for dimension in old.shape) if old.shape else None
        fields[self.field] = replace(old, shape=shape); return replace(spec, fields=fields)

class SpatialResizeField(OutputTransform):
    name = "spatial_resize_field"
    def __init__(self, field, width, height=None, method="area"):
        self.field, self.width, self.height, self.method = field, width, height or width, method; super().__init__(field=field, width=width, height=self.height, method=method)
    def compatible(self, spec): return _field(spec, self.field) is not None and _field(spec, self.field).structure == "spatial"
    def apply(self, structured_output):
        if not isinstance(structured_output, dict): raise TypeError("SpatialResizeField requires a dictionary output")
        value = structured_output[self.field]
        if hasattr(value, "shape"):
            import cv2
            interpolation = cv2.INTER_AREA if self.method == "area" else cv2.INTER_LINEAR
            resized = cv2.resize(value, (self.width, self.height), interpolation=interpolation)
        else:
            resized = _downsample(value, max(1, len(value) // self.height), self.method)
        result = dict(structured_output); result[self.field] = resized; return result
    def affected_fields(self): return [self.field]
    def output_spec(self, spec):
        fields = dict(spec.fields or {}); old = fields[self.field]; fields[self.field] = replace(old, shape=(self.height, self.width)); return replace(spec, fields=fields)
