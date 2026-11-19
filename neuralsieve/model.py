"""Generic model-modification descriptions used by structural search."""
from dataclasses import dataclass, asdict

@dataclass(frozen=True)
class ModelModification:
    modification_type: str
    component_id: str
    parameters: tuple = ()
    def to_dict(self): return {"modification_type": self.modification_type, "component_id": self.component_id, "parameters": dict(self.parameters)}
    def canonical_key(self): return (self.modification_type, self.component_id, tuple(sorted(self.parameters)))

@dataclass(frozen=True)
class AblateComponent(ModelModification):
    def __init__(self, component_id, parameters=()): object.__setattr__(self,"modification_type","ablate_component"); object.__setattr__(self,"component_id",component_id); object.__setattr__(self,"parameters",tuple(parameters.items()) if isinstance(parameters,dict) else tuple(parameters))

@dataclass
class TaskSpecificSubnetwork:
    task_contract_id: str
    source_model_id: str
    removed_components: list
    retained_components: list | None = None
    parameter_equivalent_removed: int | None = None
    parameter_equivalent_remaining: int | None = None
    measured_metrics: dict | None = None
    sample_count: int | None = None
    confidence_statistics: dict | None = None
    search_strategy: str | None = None
    parent_configuration: str | None = None
    physical_pruning_status: str = "runtime_ablation"
    fine_tuning_status: str = "not_performed"
    def to_dict(self): return asdict(self)
