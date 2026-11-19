import re
from typing import Any

def _bits_for_dtype(dtype):
    if not dtype: return 32
    match = re.search(r"(\d+)", dtype)
    return int(match.group(1)) if match else 32

def _count(value):
    if isinstance(value, (int, float)): return 1
    if hasattr(value, "size"): return int(value.size)
    if isinstance(value, (list, tuple)): return sum(_count(item) for item in value)
    return 0

def estimate_representation_bits(output: Any, spec) -> int | None:
    if getattr(spec, "fields", None):
        if not isinstance(output, dict): return None
        total = 0
        for name, field in spec.fields.items():
            if name not in output: continue
            total += _count(output[name]) * _bits_for_dtype(field.dtype)
        return total
    count = _count(output)
    return count * _bits_for_dtype(getattr(spec, "dtype", None)) if count else None
