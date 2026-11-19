import json
import sqlite3
from datetime import datetime, timezone
from .cost import normalize_cost_record, scoped_cost_savings

class ExperimentStore:
    def __init__(self, path="results/experiments.sqlite3"):
        self.path = str(path); self.connection = sqlite3.connect(self.path); self.connection.row_factory = sqlite3.Row; self._create()
    def _create(self):
        self.connection.execute("""CREATE TABLE IF NOT EXISTS experiments (experiment_id TEXT PRIMARY KEY, configuration_hash TEXT UNIQUE NOT NULL, schema_version TEXT, task_identifier TEXT, task_contract_id TEXT, teacher_identifier TEXT, teacher_checkpoint TEXT, dataset_identifier TEXT, evaluator_version TEXT, configuration_json TEXT NOT NULL, metrics_json TEXT NOT NULL, costs_json TEXT NOT NULL, runtime_seconds REAL, random_seed INTEGER, timestamp TEXT, errors_json TEXT, metadata_json TEXT, normalized_costs_json TEXT)""")
        columns = {row[1] for row in self.connection.execute("PRAGMA table_info(experiments)")}
        if "normalized_costs_json" not in columns: self.connection.execute("ALTER TABLE experiments ADD COLUMN normalized_costs_json TEXT")
        self.connection.commit()
    def add(self, experiment, configuration=None, provenance=None):
        configuration = configuration or experiment.get("configuration", experiment.get("pipeline", {})); provenance = provenance or {}
        config_json = json.dumps(configuration, sort_keys=True); config_hash = experiment.get("configuration_hash") or experiment.get("pipeline_hash") or __import__("hashlib").sha256(config_json.encode()).hexdigest()[:16]
        metadata = {**experiment.get("metadata", {}), **provenance}
        raw_costs = experiment.get("costs", experiment.get("cost_vector") or {})
        sample_count = metadata.get("sample_count") or len(metadata.get("input_image_identifiers", [])) or None
        normalized = experiment.get("normalized_cost_record") or normalize_cost_record(raw_costs, sample_count)
        metadata.setdefault("original_cost_record", raw_costs)
        metadata.setdefault("normalized_cost_record", normalized)
        values = (experiment.get("experiment_id", config_hash), config_hash, experiment.get("schema_version", "0.6"), experiment.get("task_identifier"), experiment.get("task_contract_id"), provenance.get("teacher_identifier", metadata.get("teacher_integration")), provenance.get("teacher_checkpoint", metadata.get("checkpoint")), provenance.get("dataset_identifier"), provenance.get("evaluator_version"), config_json, json.dumps(experiment.get("metrics", experiment.get("candidate_metrics") or {}), sort_keys=True), json.dumps(raw_costs, sort_keys=True), experiment.get("runtime_seconds"), experiment.get("random_seed"), experiment.get("timestamp", datetime.now(timezone.utc).isoformat()), json.dumps(experiment.get("errors", experiment.get("error")), sort_keys=True), json.dumps(metadata, sort_keys=True), json.dumps(normalized, sort_keys=True))
        self.connection.execute("INSERT OR IGNORE INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)
        self.connection.commit(); return config_hash
    def add_v06(self, record):
        """Store a native V0.6 record with explicit provenance and raw fields."""
        required = ("experiment_id", "canonical_configuration_hash", "timestamp", "task_id",
                    "teacher_id", "dataset_id", "dataset_version", "evaluator_version",
                    "requirement_profile_version", "proposal_strategy", "input_configuration",
                    "model_configuration", "output_configuration", "representation_metadata",
                    "raw_metrics", "normalized_costs", "runtime", "success_status")
        missing = [key for key in required if key not in record or record[key] is None]
        if missing: raise ValueError("native V0.6 record missing: " + ", ".join(missing))
        configuration = {"input_transforms": record["input_configuration"],
                         "model_modifications": record["model_configuration"],
                         "output_transforms": record["output_configuration"]}
        metadata = {"task_id": record["task_id"], "teacher_id": record["teacher_id"],
                    "dataset_id": record["dataset_id"], "dataset_version": record["dataset_version"],
                    "evaluator_version": record["evaluator_version"],
                    "requirement_profile_version": record["requirement_profile_version"],
                    "proposal_strategy": record["proposal_strategy"],
                    "representation_metadata": record["representation_metadata"],
                    "success_status": record["success_status"],
                    "conditional_metrics": record.get("conditional_metrics"),
                    "absolute_degradation": record.get("absolute_degradation"),
                    "base_state_metrics": record.get("base_state_metrics")}
        return self.add({"experiment_id": record["experiment_id"],
                         "configuration_hash": record["canonical_configuration_hash"],
                         "schema_version": record.get("schema_version", "0.6"), "task_identifier": record["task_id"],
                         "configuration": configuration, "metrics": record["raw_metrics"],
                         "costs": record["normalized_costs"], "runtime_seconds": record["runtime"],
                         "timestamp": record["timestamp"], "metadata": metadata}, configuration, metadata)
    def add_jsonl(self, path):
        count = 0
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    configuration = record.get("configuration", record.get("pipeline", {}))
                    config_hash = record.get("configuration_hash") or record.get("pipeline_hash") or __import__("hashlib").sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:16]
                    was_present = self.has(config_hash)
                    self.add(record)
                    if not was_present:
                        count += 1
        return count
    def normalize_existing(self):
        """Backfill scoped costs while preserving raw costs and provenance."""
        changed = 0; unknown = 0
        for row in self.all():
            normalized = row.get("normalized_costs")
            if normalized and normalized.get("normalization_status") != "unavailable" and normalized.get("sample_count"):
                continue
            metadata = row.get("metadata") or {}
            sample_count = metadata.get("sample_count") or (metadata.get("representation_metadata") or {}).get("sample_count") or len(metadata.get("input_image_identifiers", [])) or None
            normalized = normalize_cost_record(row.get("costs") or {}, sample_count)
            merged = {**metadata, "original_cost_record": row.get("costs") or {}, "normalized_cost_record": normalized}
            self.connection.execute("UPDATE experiments SET normalized_costs_json=?, metadata_json=? WHERE configuration_hash=?", (json.dumps(normalized, sort_keys=True), json.dumps(merged, sort_keys=True), row["configuration_hash"]))
            changed += 1
            unknown += normalized.get("normalization_status") == "unavailable"
        self.connection.commit()
        return {"corrected": changed - unknown, "unknown": unknown}
    def get(self, configuration_hash):
        row = self.connection.execute("SELECT * FROM experiments WHERE configuration_hash=?", (configuration_hash,)).fetchone(); return None if row is None else self._row(row)
    def all(self): return [self._row(row) for row in self.connection.execute("SELECT * FROM experiments ORDER BY timestamp")]
    def has(self, configuration_hash):
        return self.connection.execute("SELECT 1 FROM experiments WHERE configuration_hash=?", (configuration_hash,)).fetchone() is not None
    def query(self, profile=None):
        rows = self.all()
        if profile is None:
            return rows
        return [{**row, "profile": evaluate_profile(row, profile)} for row in rows]
    def coverage(self):
        rows = self.all(); names = set()
        for row in rows:
            configuration = row.get("configuration") or {}
            if not configuration.get("input_transforms") and not configuration.get("output_transforms"):
                configuration = {"input_transforms": [item for item in configuration.get("transforms", []) if item.get("domain") == "input"],
                                 "output_transforms": [item for item in configuration.get("transforms", []) if item.get("domain") == "output"]}
            for key in ("input_transforms", "output_transforms"):
                for transform in configuration.get(key, []):
                    if isinstance(transform, dict):
                        names.add(transform.get("name"))
        return {"experiments": len(rows), "transform_names": sorted(name for name in names if name),
                "tasks": sorted({row["task_identifier"] for row in rows if row["task_identifier"]})}
    def _row(self, row):
        item = dict(row)
        for key in ("configuration_json", "metrics_json", "costs_json", "errors_json", "metadata_json", "normalized_costs_json"):
            value = item.pop(key)
            item[key.removesuffix("_json")] = json.loads(value) if value else None
        item["original_cost_record"] = item.get("costs") or {}
        item["normalized_cost_record"] = item.get("normalized_costs") or item.get("metadata", {}).get("normalized_cost_record")
        return item
    def close(self): self.connection.close()

def evaluate_profile(experiment, profile):
    metrics = experiment.get("metrics", {}); failures = []
    for metric, rule in profile.items():
        for suffix, op in (("mean_min", lambda a,b:a>=b), ("worst_min", lambda a,b:a>=b), ("mean_max", lambda a,b:a<=b), ("worst_max", lambda a,b:a<=b)):
            if suffix in rule:
                actual = metrics.get(f"{metric}_{suffix.removesuffix('_min').removesuffix('_max')}")
                if actual is None or not op(actual, rule[suffix]): failures.append(f"{metric}_{suffix}")
    return {"passed": not failures, "failed_metrics": failures, "measured_capability_envelope": {metric: metrics.get(f"{metric}_mean", metrics.get(metric)) for metric in profile}}

def cost_savings(candidate_costs, baseline_costs):
    if "input_bits_per_sample" in candidate_costs or "output_bits_per_sample" in candidate_costs:
        return scoped_cost_savings(candidate_costs, baseline_costs)
    result = {}
    for name, baseline in baseline_costs.items():
        candidate = candidate_costs.get(name)
        if baseline is None or candidate in (None, 0): continue
        result[name] = {"absolute": candidate, "fraction_remaining": candidate / baseline, "fraction_saved": 1 - candidate / baseline, "compression_ratio": baseline / candidate}
    return result

def global_pareto(records, maximize_metrics=(), minimize_costs=()):
    def dominates(a, b):
        better_or_equal = True; strictly_better = False
        for metric in maximize_metrics:
            av, bv = a["metrics"].get(metric, a["metrics"].get(metric + "_mean")), b["metrics"].get(metric, b["metrics"].get(metric + "_mean"))
            if av is None or bv is None: continue
            better_or_equal &= av >= bv; strictly_better |= av > bv
        for cost in minimize_costs:
            av, bv = a["costs"].get(cost), b["costs"].get(cost)
            if av is None or bv is None: continue
            better_or_equal &= av <= bv; strictly_better |= av < bv
        return better_or_equal and strictly_better
    return [record for record in records if not any(dominates(other, record) for other in records if other is not record)]
