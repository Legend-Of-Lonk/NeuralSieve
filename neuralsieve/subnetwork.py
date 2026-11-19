"""Generic subset-search helpers for reversible structural ablation."""
from dataclasses import dataclass, asdict
import itertools

def subset_distance(left, right):
    left, right = set(left), set(right); return len(left ^ right)

@dataclass
class CapabilityDegradationSignature:
    component_or_configuration_id: str
    contract_id: str
    statistics: dict
    dominant_degraded_capabilities: list
    relatively_preserved_capabilities: list
    sample_count: int
    evidence_status: str = "measured"
    def to_dict(self): return asdict(self)

@dataclass
class ModelDegradationTrajectory:
    trajectory_id: str
    contract_id: str
    initial_model_cost: dict
    steps: list
    def to_dict(self): return asdict(self)

@dataclass
class CapabilityDeathSequence:
    trajectory_id: str
    contract_id: str
    capability: str
    first_degradation_step: int | None
    fragility_step: int | None
    failure_step: int | None
    collapse_step: int | None
    evidence_status: str = "derived_from_measured_trajectory"
    def to_dict(self): return asdict(self)

@dataclass
class CapabilityCriticalityProfile:
    component_id: str
    capability: str
    baseline_importance: float | None
    near_cliff_importance: float | None
    importance_growth: float | None
    criticality_rank: int | None
    contract_id: str
    trajectory_ids: list
    evidence_status: str = "derived"
    def to_dict(self): return asdict(self)

@dataclass
class TaskCapacityProfile:
    contract_id: str
    capability_boundaries: dict
    capacity_cliffs: list
    redundancy_clusters: list
    conditionally_critical_components: list
    minimum_observed_capacity: dict
    trajectory_variance: dict
    intra_block_capacity_profiles: dict
    evidence_coverage: dict
    def to_dict(self): return asdict(self)

@dataclass
class DamagedModelState:
    state_id: str
    parent_state_id: str | None
    contract_id: str
    cumulative_modifications: list
    removed_components: list
    partially_reduced_components: list
    retained_components: list
    parameter_equivalent_removed: int | None = None
    parameter_equivalent_remaining: int | None = None
    measured_metrics: dict | None = None
    capability_states: dict | None = None
    sample_set_id: str | None = None
    provenance: dict | None = None
    def to_dict(self): return asdict(self)

@dataclass
class ConditionalComponentProbe:
    base_state_id: str
    component_id: str
    candidate_modification: dict
    contract_id: str
    baseline_metrics: dict
    modified_metrics: dict
    degradation_statistics: dict
    conditional_importance: dict
    sample_count: int
    evidence_status: str = "directly_measured_conditional"
    def to_dict(self): return asdict(self)

@dataclass
class ConditionalCriticalityEvent:
    base_state_id: str
    component_id: str
    capability: str
    importance_before: float
    conditional_importance: float
    importance_growth: float
    state_before: str
    state_after: str
    cliff_triggered: bool
    evidence_status: str = "directly_measured_conditional"
    def to_dict(self): return asdict(self)

@dataclass
class FunctionalRoleTransition:
    component_id: str
    capability: str
    previous_role: str
    new_role: str
    base_state_id: str
    evidence_status: str = "derived_from_direct_measurement"
    def to_dict(self): return asdict(self)

class GreedyRemovalSearch:
    name = "greedy_removal"
    def __init__(self, component_ids, evaluate, acceptable, max_steps=None): self.component_ids=list(component_ids); self.evaluate=evaluate; self.acceptable=acceptable; self.max_steps=max_steps or len(self.component_ids)
    def run(self):
        removed=[]; steps=[]; remaining=list(self.component_ids)
        for index in range(self.max_steps):
            candidates=[]
            for component in remaining:
                subset=tuple(sorted(removed+[component])); result=self.evaluate(subset)
                if self.acceptable(result): candidates.append((result,component))
            if not candidates: break
            result,component=min(candidates,key=lambda item:item[0].get("risk_score",float("inf"))); removed.append(component); remaining.remove(component); steps.append({"step_index":index+1,"modification":component,"cumulative_modifications":sorted(removed),"result":result,"parent_step":index})
        return steps

class LocalSubsetSearch:
    name = "local_subset"
    def __init__(self, seed_subsets, component_ids, evaluate, budget=20): self.seed_subsets=[tuple(sorted(x)) for x in seed_subsets]; self.component_ids=list(component_ids); self.evaluate=evaluate; self.budget=budget
    def candidates(self):
        seen=set(); result=[]
        for seed in self.seed_subsets:
            for component in self.component_ids:
                subset=tuple(sorted(set(seed)|{component}))
                if subset not in seen: seen.add(subset); result.append(subset)
        return result[:self.budget]

class NoveltySubsetSearch:
    name = "novelty_subset"
    def __init__(self, component_ids, measured=(), budget=20): self.component_ids=list(component_ids); self.measured=[tuple(x) for x in measured]; self.budget=budget
    def generate(self):
        pool=[subset for size in range(1,min(3,len(self.component_ids))+1) for subset in itertools.combinations(self.component_ids,size)]; selected=[]
        while pool and len(selected)<self.budget:
            candidate=max(pool,key=lambda item:min([subset_distance(item,other) for other in self.measured+selected] or [float("inf")])); selected.append(candidate); pool.remove(candidate)
        return selected

class ExhaustiveSubsetSearch:
    name = "exhaustive_subset"
    def __init__(self, component_ids, max_components=12): self.component_ids=list(component_ids); self.max_components=max_components
    def generate(self):
        if len(self.component_ids)>self.max_components: raise ValueError("exhaustive subset search exceeds configured component limit")
        return [subset for size in range(1,len(self.component_ids)+1) for subset in itertools.combinations(self.component_ids,size)]
