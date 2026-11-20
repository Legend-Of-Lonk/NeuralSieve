"""NeuralSieve: task-aware input information ablation experiments."""
from .adapters import InputAdapter, OutputAdapter, CallableInputAdapter, CallableOutputAdapter
from .evaluator import Evaluator
from .experiment import ExperimentRunner, ExperimentRecord
from .requirements import Requirement, Minimum, Maximum, RelativeRetention, DatasetRequirement
from .specs import InputSpec, OutputFieldSpec, OutputSpec
from .information import estimate_representation_bits
from .task import Task
from .pipeline import TransformPipeline
from .cost import CostVector, estimate_input_bits
from .search import ExhaustiveSearch, GreedySearch, pareto_frontier, select_best
from .config import ExternalProjectSpec, NeuralSieveConfig
from .contracts import TaskContract, compression_ratios
from .representation import build_representation_space, build_joint_candidates, build_local_cross_product
from .profiler import ComponentSpec, ModelProfiler, TorchHookProfiler, greedy_runtime_ablation
from .candidate import CandidateConfiguration
from .model import ModelModification, AblateComponent, TaskSpecificSubnetwork
from .subnetwork import (CapabilityDegradationSignature, ModelDegradationTrajectory, CapabilityDeathSequence, CapabilityCriticalityProfile, TaskCapacityProfile, DamagedModelState, ConditionalComponentProbe, ConditionalCriticalityEvent, FunctionalRoleTransition, GreedyRemovalSearch, LocalSubsetSearch, NoveltySubsetSearch, ExhaustiveSubsetSearch, subset_distance)
from .database import ExperimentStore, evaluate_profile, cost_savings, global_pareto
from .cost import normalize_cost_record, scoped_cost_savings
from .optimization import (RandomSearch, NoveltySearch, StrategyMixer, SurrogateGuidedSearch,
                           ConfigurationEncoder, SurrogateModel, configuration_distance, novelty_score)
from .materialization import MaterializationResult, ModelMaterializer, DAV2BlockMaterializer, DAV2StructuredMaterializer
from .classification import SingleTargetClassificationEvaluator
from .backend import BackendCapabilities, ModelBackend, BackendRegistry, load_user_object
from .workflow import MeasurementWorkflow
from .standard_output import STANDARD_SCHEMA_VERSION, add_physical_candidate
from .dependency import (StructuralNode, DependencyEdge, CandidateDependencyPath,
                         RefinementDecision, DependencyGraph,
                         build_dependency_graph, rank_candidate_paths,
                         refinement_decisions, export_analysis)

__all__ = ["InputAdapter", "OutputAdapter", "CallableInputAdapter", "CallableOutputAdapter", "Evaluator", "ExperimentRunner", "ExperimentRecord", "Requirement", "Minimum", "Maximum", "RelativeRetention", "DatasetRequirement", "InputSpec", "OutputFieldSpec", "OutputSpec", "estimate_representation_bits", "Task", "TransformPipeline", "CostVector", "estimate_input_bits", "normalize_cost_record", "scoped_cost_savings", "ExhaustiveSearch", "GreedySearch", "pareto_frontier", "select_best", "ExternalProjectSpec", "NeuralSieveConfig", "TaskContract", "compression_ratios", "build_representation_space", "build_joint_candidates", "build_local_cross_product", "ComponentSpec", "ModelProfiler", "TorchHookProfiler", "greedy_runtime_ablation", "CandidateConfiguration", "ModelModification", "AblateComponent", "TaskSpecificSubnetwork", "CapabilityDegradationSignature", "ModelDegradationTrajectory", "CapabilityDeathSequence", "CapabilityCriticalityProfile", "TaskCapacityProfile", "DamagedModelState", "ConditionalComponentProbe", "ConditionalCriticalityEvent", "FunctionalRoleTransition", "GreedyRemovalSearch", "LocalSubsetSearch", "NoveltySubsetSearch", "ExhaustiveSubsetSearch", "subset_distance", "ExperimentStore", "evaluate_profile", "cost_savings", "global_pareto", "RandomSearch", "NoveltySearch", "StrategyMixer", "SurrogateGuidedSearch", "ConfigurationEncoder", "SurrogateModel", "configuration_distance", "novelty_score", "MaterializationResult", "ModelMaterializer", "DAV2BlockMaterializer", "DAV2StructuredMaterializer", "StructuralNode", "DependencyEdge", "CandidateDependencyPath", "RefinementDecision", "DependencyGraph", "build_dependency_graph", "rank_candidate_paths", "refinement_decisions", "export_analysis"]
