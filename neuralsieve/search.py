from dataclasses import dataclass
from itertools import product
from .pipeline import TransformPipeline

def select_best(records, cost_function=None):
    """Return a scalar-objective winner only when the caller supplies one."""
    if cost_function is None: return None
    valid = [record for record in records if record.passed and record.cost_vector]
    return min(valid, key=lambda record: cost_function(record.cost_vector)) if valid else None

class ExhaustiveSearch:
    name = "exhaustive"
    def __init__(self, input_options, output_options):
        self.input_options, self.output_options = list(input_options), list(output_options)
    def generate(self):
        seen = set()
        for inputs, outputs in product(self.input_options, self.output_options):
            pipeline = TransformPipeline(inputs, outputs)
            if pipeline.canonical_hash() not in seen:
                seen.add(pipeline.canonical_hash()); yield pipeline
    def run(self, runner): return runner.run_joint_experiments(list(self.generate()), search_strategy=self.name)

class GreedySearch:
    name = "greedy"
    def __init__(self, simplifications): self.simplifications = list(simplifications)
    def run(self, runner):
        current = TransformPipeline(); evaluated = []
        baseline, first = runner.run_joint_experiments([current], search_strategy=self.name); evaluated.extend(first)
        while True:
            candidates = [TransformPipeline(current.input_transforms + p.input_transforms, current.output_transforms + p.output_transforms) for p in self.simplifications]
            candidates = [candidate for candidate in candidates if candidate.canonical_hash() != current.canonical_hash()]
            if not candidates: break
            _, records = runner.run_joint_experiments(candidates, search_strategy=self.name, parent_candidate=current.canonical_hash())
            evaluated.extend(records)
            valid = [record for record in records if record.passed and record.cost_vector]
            if not valid: break
            best = min(valid, key=lambda record: tuple(value if value is not None else float("inf") for value in (record.cost_vector["estimated_input_bits"], record.cost_vector["estimated_output_bits"])))
            if best.pipeline_hash == current.canonical_hash(): break
            current = next(candidate for candidate in candidates if candidate.canonical_hash() == best.pipeline_hash)
        return baseline, evaluated

def pareto_frontier(records):
    valid = [record for record in records if record.passed and record.cost_vector]
    def dominates(a, b):
        a_cost, b_cost = a.cost_vector, b.cost_vector
        dimensions = ("estimated_input_bits", "estimated_output_bits", "runtime_seconds")
        comparable = [(a_cost.get(d), b_cost.get(d)) for d in dimensions if a_cost.get(d) is not None and b_cost.get(d) is not None]
        return bool(comparable) and all(left <= right for left, right in comparable) and any(left < right for left, right in comparable)
    return [candidate for candidate in valid if not any(dominates(other, candidate) for other in valid if other is not candidate)]
