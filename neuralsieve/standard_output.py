"""Canonical candidate output format used by NeuralSieve runs."""
import hashlib
import json

STANDARD_SCHEMA_VERSION = "1.1.0"

def add_physical_candidate(store, item, *, task_identifier, contract_id, sample_count, evidence_status="directly_measured_physical_candidate", provenance=None, evaluator_version=None):
    removed = list(item.get("removed_components") or [])
    configuration = {"schema_version": STANDARD_SCHEMA_VERSION, "contract_id": contract_id, "sample_count": sample_count, "modifications": [{"component_id": component, "modification_type": "physical_structural_reduction"} for component in removed]}
    if evaluator_version:
        configuration["evaluator_version"] = str(evaluator_version)
    candidate_id = item.get("candidate_id") or hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:20]
    item = {**item, "candidate_id": candidate_id, "contract_id": contract_id, "removed_components": removed}
    before = item.get("parameter_count_before"); after = item.get("parameter_count_after")
    removed_parameters = item.get("parameter_equivalent_removed", (before - after) if before is not None and after is not None else None)
    item["parameter_equivalent_removed"] = removed_parameters
    item.setdefault("compression_fraction", removed_parameters / before if before and removed_parameters is not None else 0.0)
    metadata = {"v11_candidate": item, "contract_id": contract_id, "sample_count": sample_count, "evidence_status": evidence_status, **(provenance or {})}
    if evaluator_version:
        metadata["evaluator_version"] = str(evaluator_version)
    store.add({"experiment_id": f"v11-{candidate_id}", "configuration_hash": candidate_id, "schema_version": STANDARD_SCHEMA_VERSION, "task_identifier": task_identifier, "configuration": configuration, "metrics": item.get("metrics") or {}, "costs": {"parameter_equivalent_removed": removed_parameters, "parameter_equivalent_remaining": after, "sample_count": sample_count}, "runtime_seconds": item.get("runtime_seconds", 0), "metadata": metadata}, configuration)
    return candidate_id
