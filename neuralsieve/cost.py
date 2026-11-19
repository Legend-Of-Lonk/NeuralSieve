from dataclasses import asdict, dataclass
from .information import estimate_representation_bits

@dataclass(frozen=True)
class CostVector:
    estimated_input_bits: int | None = None
    estimated_output_bits: int | None = None
    runtime_seconds: float | None = None
    input_scalar_count: int | None = None
    output_scalar_count: int | None = None
    input_bits_per_sample: int | None = None
    output_bits_per_sample: float | None = None
    input_bits_dataset_total: int | None = None
    output_bits_dataset_total: int | None = None
    sample_count: int | None = None
    def to_dict(self): return asdict(self)

def normalize_cost_record(raw, sample_count=None):
    """Return explicitly scoped costs without destroying the original record.

    Legacy runner records used input bits per sample and output bits summed over
    the dataset.  That convention is only normalized when a sample count is
    available; otherwise the ambiguous value remains unknown.
    """
    raw = raw or {}
    count = sample_count if isinstance(sample_count, int) and sample_count > 0 else raw.get("sample_count")
    if not isinstance(count, int) or count <= 0: count = None
    input_value = raw.get("input_bits_per_sample", raw.get("estimated_input_bits", raw.get("input_bits")))
    output_value = raw.get("output_bits_per_sample")
    status = "exact" if ("input_bits_per_sample" in raw or "output_bits_per_sample" in raw) else "unavailable"
    if output_value is None and "estimated_output_bits" in raw:
        output_value = raw.get("estimated_output_bits") / count if count else None
        status = "inferred" if output_value is not None else "unavailable"
    if input_value is not None and output_value is not None and status == "unavailable": status = "inferred"
    input_total = input_value * count if input_value is not None and count else raw.get("input_bits_dataset_total")
    output_total = raw.get("output_bits_dataset_total")
    if output_total is None and output_value is not None and count: output_total = output_value * count
    result = {
        "input_bits_per_sample": input_value,
        "output_bits_per_sample": output_value,
        "input_bits_dataset_total": input_total,
        "output_bits_dataset_total": output_total,
        "input_scalar_count_per_sample": raw.get("input_scalar_count_per_sample", raw.get("input_scalar_count")),
        "output_scalar_count_per_sample": raw.get("output_scalar_count_per_sample", raw.get("output_scalar_count")),
        "sample_count": count,
        "runtime_seconds": raw.get("runtime_seconds"),
        "normalization_status": status,
    }
    if input_value is not None and output_value is not None:
        result["combined_bits_per_sample"] = input_value + output_value
    if input_total is not None and output_total is not None:
        result["combined_bits_dataset_total"] = input_total + output_total
    return result

def scoped_cost_savings(candidate, baseline):
    """Compare only matching per-sample or matching dataset-total fields."""
    result = {}
    for scope in ("per_sample", "dataset_total"):
        result[scope] = {}
        for quantity in ("input_bits", "output_bits"):
            key = f"{quantity}_{scope}"
            base, value = baseline.get(key), candidate.get(key)
            if base in (None, 0) or value in (None, 0): continue
            result[scope][quantity] = {"absolute": value, "fraction_remaining": value / base,
                                       "fraction_saved": 1 - value / base, "compression_ratio": base / value}
    base = baseline.get("combined_bits_per_sample"); value = candidate.get("combined_bits_per_sample")
    if base not in (None, 0) and value not in (None, 0):
        result["combined_bits_per_sample"] = {"absolute": value, "compression_ratio": base / value,
                                               "fraction_remaining": value / base, "fraction_saved": 1 - value / base}
    return result

def _bits(dtype):
    if not dtype: return 32
    digits = "".join(character for character in dtype if character.isdigit())
    return int(digits) if digits else 32

def estimate_input_bits(spec, transforms=(), samples=None):
    if spec.modality != "image": return None
    shape = spec.shape
    if shape is None and samples:
        sample = samples[0]
        if hasattr(sample, "size"): shape = (sample.size[1], sample.size[0], spec.channels or 3)
        elif hasattr(sample, "shape"): shape = tuple(sample.shape)
    if not shape: return None
    if len(shape) == 3 and spec.channels == shape[0]:
        channels, height, width = shape
    elif len(shape) == 3:
        height, width, channels = shape
    else:
        channels = spec.channels or 1; height, width = shape[-2:]
    bits = _bits(spec.dtype)
    for transform in transforms:
        if transform.name == "resize": width, height = transform.width, transform.height
        elif transform.name == "grayscale": channels, bits = 1, bits
        elif transform.name == "quantize": bits = transform.bits
    return height * width * channels * bits

def pipeline_cost(input_spec, output_spec, samples, outputs, pipeline, runtime=None):
    input_bits = estimate_input_bits(input_spec, pipeline.input_transforms, samples)
    output_bits = sum((estimate_representation_bits(output, output_spec) or 0) for output in outputs) or None
    input_count = None if input_bits is None else input_bits // 32
    output_count = None
    sample_count = len(samples) or None
    output_per_sample = output_bits / sample_count if output_bits is not None and sample_count else None
    return CostVector(input_bits, output_bits, runtime, input_count, output_count,
                      input_bits, output_per_sample,
                      input_bits * sample_count if input_bits is not None and sample_count else None,
                      output_bits, sample_count)
