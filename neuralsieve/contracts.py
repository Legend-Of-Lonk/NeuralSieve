import json
from dataclasses import asdict, dataclass

@dataclass
class TaskContract:
    evaluator_profile: str
    input_representation: dict
    output_representation: dict
    requirements: dict
    measured_metrics: dict
    representation_cost: dict
    def to_dict(self): return asdict(self)
    def save(self, path):
        with open(path, "w", encoding="utf-8") as stream: json.dump(self.to_dict(), stream, indent=2, sort_keys=True)

def compression_ratios(baseline_input, candidate_input, baseline_output, candidate_output):
    def ratio(before, after): return None if not before or after is None else before / after
    combined_before = None if baseline_input is None or baseline_output is None else baseline_input + baseline_output
    combined_after = None if candidate_input is None or candidate_output is None else candidate_input + candidate_output
    return {"input_ratio": ratio(baseline_input, candidate_input), "output_ratio": ratio(baseline_output, candidate_output), "combined_ratio": ratio(combined_before, combined_after)}
