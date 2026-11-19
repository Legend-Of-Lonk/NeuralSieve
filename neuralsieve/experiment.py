import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from .information import estimate_representation_bits
from .cost import pipeline_cost
from .pipeline import TransformPipeline
from .candidate import CandidateConfiguration

def _jsonable(value):
    if isinstance(value, dict): return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try: return value.item()
        except (ValueError, AttributeError): pass
    return value

@dataclass
class ExperimentRecord:
    schema_version: str; experiment_id: str; timestamp: str; task_identifier: str
    transform_domain: str; transforms: list; transform: dict; affected_fields: list
    input_spec: dict; output_spec: dict; baseline_metrics: dict; candidate_metrics: dict | None
    requirement_results: list; passed: bool
    baseline_estimated_representation_bits: int | None
    candidate_estimated_representation_bits: int | None
    candidate_output_schema: dict | None; runtime_seconds: float; random_seed: int | None
    error: str | None = None; incompatibility_reason: str | None = None
    evaluator_error: str | None = None; notes: str | None = None
    pipeline: dict | None = None; pipeline_hash: str | None = None
    search_strategy: str | None = None; parent_candidate: str | None = None
    cost_vector: dict | None = None; compatibility_status: str | None = None
    metadata: dict | None = None; evaluation_reconstruction: str | None = None
    def to_dict(self): return _jsonable(asdict(self))

class ExperimentRunner:
    def __init__(self, task, evaluator, requirements, seed=None, result_path=None, metadata=None, schema_version="0.3", workers=1):
        self.task, self.evaluator, self.requirements = task, evaluator, list(requirements)
        self.seed, self.result_path = seed, result_path
        self.metadata = metadata or {}
        self.schema_version = schema_version
        self.workers = max(1, int(workers))
        self._baseline_cache = None
        self._forward_cache = {}
        self.cache_stats = {"teacher_forward_passes": 0, "cache_hits": 0, "cache_misses": 0, "forward_passes_avoided": 0}
    def _outputs(self, samples):
        def run_one(sample): return self.task.output_adapter.adapt(self.task.teacher(self.task.input_adapter.adapt(sample)))
        if self.workers == 1 or len(samples) < 2: return [run_one(sample) for sample in samples]
        with ThreadPoolExecutor(max_workers=self.workers) as executor: return list(executor.map(run_one, samples))
    def run_baseline(self, samples=None):
        samples = list(self.task.samples if samples is None else samples); reference = self._outputs(samples)
        metrics = self.evaluator.evaluate(reference, reference, samples)
        bits = sum((estimate_representation_bits(output, self.task.output_spec) or 0) for output in reference) or None
        return samples, reference, metrics, bits

    def _cached_baseline(self):
        if self._baseline_cache is None: self._baseline_cache = self.run_baseline()
        return self._baseline_cache
    def _check_requirements(self, metrics, baseline):
        results = []
        for requirement in self.requirements:
            ok, actual, description = requirement.check(metrics, baseline)
            results.append({"metric": requirement.metric, "passed": ok, "actual": actual, "description": description})
        return results, all(result["passed"] for result in results)
    def _record(self, domain, transform, baseline_metrics, baseline_bits, candidate_metrics, results, passed, candidate_bits, candidate_spec, start, error=None, incompatible=None, evaluator_error=None):
        transform_dict = transform.to_dict()
        record = ExperimentRecord("0.2", str(uuid.uuid4()), datetime.now(timezone.utc).isoformat(), self.task.identifier, domain, [{"domain": domain, **transform_dict}], transform_dict, list(getattr(transform, "affected_fields", lambda: [])()), self.task.input_spec.to_dict(), candidate_spec.to_dict() if candidate_spec else self.task.output_spec.to_dict(), baseline_metrics, candidate_metrics, results, passed, baseline_bits, candidate_bits, candidate_spec.to_dict() if candidate_spec else None, time.perf_counter() - start, self.seed, error, incompatible, evaluator_error, metadata=self.metadata, evaluation_reconstruction=getattr(self.evaluator, "reconstruction", None))
        if self.result_path:
            with open(self.result_path, "a", encoding="utf-8") as stream: stream.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
        return record
    def run_input_experiments(self, transforms):
        samples, reference, baseline, baseline_bits = self._cached_baseline(); records = []
        for transform in transforms:
            start = time.perf_counter(); metrics = None; results = []; passed = False; error = incompatible = evaluator_error = None
            try:
                if not transform.compatible(self.task.input_spec): incompatible = "transform is incompatible with InputSpec"; raise ValueError(incompatible)
                candidate_samples = [transform.apply(sample) for sample in samples]
                try: metrics = self.evaluator.evaluate(reference, self._outputs(candidate_samples), samples)
                except Exception as exc: evaluator_error = f"{type(exc).__name__}: {exc}"; raise
                results, passed = self._check_requirements(metrics, baseline)
            except Exception as exc: error = f"{type(exc).__name__}: {exc}"
            records.append(self._record("input", transform, baseline, baseline_bits, metrics, results, passed, None, None, start, error, incompatible, evaluator_error))
        return baseline, records
    def run_output_experiments(self, transforms):
        samples, reference, baseline, baseline_bits = self._cached_baseline(); records = []
        for transform in transforms:
            start = time.perf_counter(); metrics = None; results = []; passed = False; error = incompatible = evaluator_error = None; candidate_bits = None; candidate_spec = None
            try:
                if not transform.compatible(self.task.output_spec): incompatible = "transform is incompatible with OutputSpec"; raise ValueError(incompatible)
                candidate_spec = transform.output_spec(self.task.output_spec)
                candidate_outputs = [transform.apply(output) for output in reference]
                candidate_bits = sum((estimate_representation_bits(output, candidate_spec) or 0) for output in candidate_outputs) or None
                try: metrics = self.evaluator.evaluate(reference, candidate_outputs, samples)
                except Exception as exc: evaluator_error = f"{type(exc).__name__}: {exc}"; raise
                results, passed = self._check_requirements(metrics, baseline)
            except Exception as exc: error = f"{type(exc).__name__}: {exc}"
            records.append(self._record("output", transform, baseline, baseline_bits, metrics, results, passed, candidate_bits, candidate_spec, start, error, incompatible, evaluator_error))
        return baseline, records
    def run_joint_experiments(self, pipelines, search_strategy=None, parent_candidate=None):
        samples, reference, baseline, baseline_bits = self._cached_baseline(); records = []; seen = set()
        for pipeline in pipelines:
            if not isinstance(pipeline, TransformPipeline): raise TypeError("joint candidates must be TransformPipeline objects")
            if pipeline.canonical_hash() in seen: continue
            seen.add(pipeline.canonical_hash()); start = time.perf_counter(); metrics = None; results = []; passed = False; error = incompatible = evaluator_error = None; candidate_outputs = None; candidate_spec = None; cost = None
            try:
                valid, reason = pipeline.validate(self.task.input_spec, self.task.output_spec)
                if not valid: incompatible = reason; raise ValueError(reason)
                candidate_spec = self.task.output_spec
                for transform in pipeline.output_transforms: candidate_spec = transform.output_spec(candidate_spec)
                input_key = CandidateConfiguration(pipeline.input_transforms).canonical_hash()
                if input_key in self._forward_cache:
                    base_outputs = self._forward_cache[input_key]; self.cache_stats["cache_hits"] += 1; self.cache_stats["forward_passes_avoided"] += len(samples)
                else:
                    def run_teacher(sample):
                        transformed = pipeline.apply_input(sample)
                        adapted = self.task.input_adapter.adapt(transformed)
                        raw_output = self.task.teacher(adapted)
                        self.cache_stats["teacher_forward_passes"] += 1
                        return self.task.output_adapter.adapt(raw_output)
                    if self.workers == 1 or len(samples) < 2: base_outputs = [run_teacher(sample) for sample in samples]
                    else:
                        with ThreadPoolExecutor(max_workers=self.workers) as executor: base_outputs = list(executor.map(run_teacher, samples))
                    self.cache_stats["cache_misses"] += 1; self._forward_cache[input_key] = base_outputs
                candidate_outputs = [pipeline.apply_output(output) for output in base_outputs]
                try: metrics = self.evaluator.evaluate(reference, candidate_outputs, samples)
                except Exception as exc: evaluator_error = f"{type(exc).__name__}: {exc}"; raise
                results, passed = self._check_requirements(metrics, baseline)
                cost = pipeline_cost(self.task.input_spec, candidate_spec, samples, candidate_outputs, pipeline, time.perf_counter() - start).to_dict()
            except Exception as exc: error = f"{type(exc).__name__}: {exc}"
            transform_dict = pipeline.to_dict()
            record = ExperimentRecord(self.schema_version, str(uuid.uuid4()), datetime.now(timezone.utc).isoformat(), self.task.identifier, "joint", transform_dict["transforms"], transform_dict, pipeline.affected_fields(), self.task.input_spec.to_dict(), candidate_spec.to_dict() if candidate_spec else self.task.output_spec.to_dict(), baseline, metrics, results, passed, baseline_bits, cost.get("estimated_output_bits") if cost else None, candidate_spec.to_dict() if candidate_spec else None, time.perf_counter() - start, self.seed, error, incompatible, evaluator_error, pipeline=transform_dict, pipeline_hash=pipeline.canonical_hash(), search_strategy=search_strategy, parent_candidate=parent_candidate, cost_vector=cost, compatibility_status="compatible" if incompatible is None else "incompatible", metadata=self.metadata, evaluation_reconstruction=getattr(self.evaluator, "reconstruction", None))
            if self.result_path:
                with open(self.result_path, "a", encoding="utf-8") as stream: stream.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
            records.append(record)
        return baseline, records
    def run(self, transforms): return self.run_input_experiments(transforms)
