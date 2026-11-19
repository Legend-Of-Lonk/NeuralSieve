"""Shared measurement workflow independent of model family or task."""
from dataclasses import dataclass
from .standard_output import add_physical_candidate


@dataclass
class MeasurementWorkflow:
    backend: object
    evaluator: object
    store: object
    task_identifier: str
    contract_id: str

    def measure(self, model, samples, candidate_ids):
        references = [self.backend.predict(model, sample) for sample in samples]
        records = []
        for component_ids in candidate_ids:
            materialized, materialization = self.backend.materialize(model, component_ids)
            candidates = [self.backend.predict(materialized, sample) for sample in samples]
            metrics = self.evaluator.evaluate(references, candidates, samples)
            item = {"removed_components": list(component_ids), "metrics": metrics, "evaluator_quality_score": metrics.get("evaluator_quality"), "physical_materialization": materialization}
            item.update({key: value for key, value in materialization.items() if key in ("parameter_count_before", "parameter_count_after", "parameter_equivalent_removed", "compression_fraction")})
            add_physical_candidate(self.store, item, task_identifier=self.task_identifier, contract_id=self.contract_id, sample_count=len(samples))
            records.append(item)
        return records
