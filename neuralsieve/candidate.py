import hashlib
import json
from dataclasses import dataclass
from .pipeline import TransformPipeline

@dataclass(frozen=True)
class CandidateConfiguration:
    input_transforms: tuple = ()
    model_modifications: tuple = ()
    output_transforms: tuple = ()
    def __init__(self, input_transforms=(), model_modifications=(), output_transforms=()):
        object.__setattr__(self, "input_transforms", tuple(input_transforms)); object.__setattr__(self, "model_modifications", tuple(model_modifications)); object.__setattr__(self, "output_transforms", tuple(output_transforms))
    @classmethod
    def from_pipeline(cls, pipeline, model_modifications=()): return cls(pipeline.input_transforms, model_modifications, pipeline.output_transforms)
    def to_dict(self):
        modifications=[]
        for modification in self.model_modifications:
            modifications.append(modification.to_dict() if hasattr(modification,"to_dict") else modification)
        modifications.sort(key=lambda item: json.dumps(item,sort_keys=True))
        return {"input_transforms": [t.to_dict() for t in self.input_transforms], "model_modifications": modifications, "output_transforms": [t.to_dict() for t in self.output_transforms]}
    def canonical_json(self): return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
    def canonical_hash(self): return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]
    def to_pipeline(self): return TransformPipeline(self.input_transforms, self.output_transforms)
