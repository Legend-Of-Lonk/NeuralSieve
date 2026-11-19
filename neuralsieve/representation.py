from itertools import product
from .transforms import QuantizeField, Resize, SpatialResizeField
from .pipeline import TransformPipeline

def build_representation_space(config, field="depth"):
    search = config.get("representation_search", config); input_options = [()]
    resolutions = search.get("input_resolution", {}).get("values", [])
    for resolution in resolutions: input_options.append((Resize(int(resolution)),))
    output_options = [()]
    output_resolutions = search.get("output_resolution", {}).get("values", [])
    bits = search.get("output_bits", {}).get("values", [32, 8, 4, 2, 1])
    for resolution, bit_depth in product(output_resolutions, bits):
        transforms = []
        if resolution != "original": transforms.append(SpatialResizeField(field, int(resolution[0]), int(resolution[1])))
        if bit_depth not in (None, 32): transforms.append(QuantizeField(field, int(bit_depth)))
        if transforms: output_options.append(tuple(transforms))
    return input_options, output_options

def build_joint_candidates(config, field="depth"):
    search = config.get("representation_search", config); candidates = []
    for item in search.get("joint_candidates", []):
        input_transforms = () if item.get("input") in (None, "original") else (Resize(int(item["input"])),)
        output_transforms = []
        if item.get("output") not in (None, "original"):
            width, height = item["output"]; output_transforms.append(SpatialResizeField(field, int(width), int(height)))
        if item.get("bits") not in (None, 32): output_transforms.append(QuantizeField(field, int(item["bits"])))
        candidates.append(TransformPipeline(input_transforms, tuple(output_transforms)))
    return candidates

def _transform_items(record): return record.pipeline.get("transforms", []) if getattr(record, "pipeline", None) else []

def _near_boundary(values, statuses, count, include_baseline=True):
    values = list(values); statuses = list(statuses); transition = None
    for index in range(len(values) - 1):
        if statuses[index] != statuses[index + 1]: transition = index; break
    if transition is None: selected = list(range(min(len(values), count)))
    else:
        half = max(1, count // 2); start = max(0, transition - half + 1); selected = list(range(start, min(len(values), start + count)))
    if include_baseline and values and 0 not in selected: selected.insert(0, 0)
    return [values[index] for index in selected]

def build_local_cross_product(input_records, output_records, config, field="depth"):
    """Build a bounded local interaction surface around isolated cliffs."""
    search = config.get("representation_search", config); options = config.get("joint_search", {}); input_values = sorted({record.transform.get("parameters", {}).get("width") for record in input_records if record.transform.get("parameters", {}).get("width") is not None}, reverse=True)
    input_status = [next((record.passed for record in input_records if record.transform.get("parameters", {}).get("width") == value), False) for value in input_values]
    input_values = _near_boundary(input_values, input_status, int(options.get("input_neighbor_count", 3)), options.get("include_baseline_neighbors", True))
    resolution_values = search.get("output_resolution", {}).get("values", ["original"]); precision_values = search.get("output_bits", {}).get("values", [32, 8, 4, 2, 1])
    resolution_status = []
    for value in resolution_values:
        resolution_status.append(True if value == "original" else any(record.passed for record in output_records if len(_transform_items(record)) == 1 and any(item["name"] == "spatial_resize_field" and item["parameters"].get("width") == value[0] for item in _transform_items(record))))
    precision_status = []
    for value in precision_values:
        precision_status.append(True if value == 32 else any(record.passed for record in output_records if len(_transform_items(record)) == 1 and any(item["name"] == "quantize_field" and item["parameters"].get("bits") == value for item in _transform_items(record))))
    resolutions = _near_boundary(resolution_values, resolution_status, int(options.get("output_resolution_neighbor_count", 3)), options.get("include_baseline_neighbors", True))
    precisions = _near_boundary(precision_values, precision_status, int(options.get("output_precision_neighbor_count", 2)), options.get("include_baseline_neighbors", True))
    candidates = []
    for input_value, resolution, precision in product(input_values, resolutions, precisions):
        inputs = () if input_value is None else (Resize(int(input_value)),); outputs = []
        if resolution != "original": outputs.append(SpatialResizeField(field, int(resolution[0]), int(resolution[1])))
        if precision not in (None, 32): outputs.append(QuantizeField(field, int(precision)))
        candidates.append(TransformPipeline(inputs, tuple(outputs)))
    unique = {candidate.canonical_hash(): candidate for candidate in candidates}; candidates = list(unique.values()); limit = int(options.get("max_candidates", 250)); omitted = max(0, len(candidates) - limit)
    return candidates[:limit], {"input_values": input_values, "output_resolutions": resolutions, "output_precisions": precisions, "candidate_count": len(candidates[:limit]), "omitted": omitted}
