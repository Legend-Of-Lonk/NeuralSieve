import hashlib
import json
from dataclasses import dataclass

@dataclass(frozen=True)
class TransformPipeline:
    input_transforms: tuple = ()
    output_transforms: tuple = ()
    def __init__(self, input_transforms=(), output_transforms=()):
        def unique(transforms):
            result, seen = [], set()
            for transform in transforms:
                key = json.dumps(transform.to_dict(), sort_keys=True, separators=(",", ":"))
                if key not in seen: result.append(transform); seen.add(key)
            return tuple(result)
        object.__setattr__(self, "input_transforms", unique(input_transforms))
        object.__setattr__(self, "output_transforms", unique(output_transforms))
    def validate(self, input_spec, output_spec):
        current_input = input_spec
        for transform in self.input_transforms:
            if not transform.compatible(current_input): return False, f"{transform.name} is incompatible with InputSpec"
            if transform.name == "resize" and sum(t.name == "resize" for t in self.input_transforms) > 1:
                return False, "multiple resize transforms are not a valid search pipeline"
            current_input = getattr(transform, "output_spec", lambda spec: spec)(current_input)
        current_output = output_spec
        for transform in self.output_transforms:
            if not transform.compatible(current_output): return False, f"{transform.name} is incompatible with OutputSpec"
            current_output = transform.output_spec(current_output)
        return True, None
    def apply_input(self, sample):
        for transform in self.input_transforms: sample = transform.apply(sample)
        return sample
    def apply_output(self, output):
        for transform in self.output_transforms: output = transform.apply(output)
        return output
    def to_dict(self):
        return {"transforms": [{"domain": "input", **t.to_dict()} for t in self.input_transforms] + [{"domain": "output", **t.to_dict()} for t in self.output_transforms]}
    def canonical_json(self): return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
    def canonical_hash(self): return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]
    def affected_fields(self):
        return [field for transform in self.output_transforms for field in getattr(transform, "affected_fields", lambda: [])()]
