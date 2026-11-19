from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from contextlib import contextmanager, ExitStack

@dataclass
class ComponentSpec:
    component_id: str
    component_type: str
    module_path: str
    layer_index: int | None = None
    group_index: int | None = None
    parameter_count_estimate: int | None = None
    estimated_macs: int | None = None
    metadata: dict = field(default_factory=dict)
    def to_dict(self): return asdict(self)

class ModelProfiler(ABC):
    @abstractmethod
    def discover_components(self, model): raise NotImplementedError
    @abstractmethod
    def describe_component(self, model, component): raise NotImplementedError
    @abstractmethod
    def ablate(self, model, component): raise NotImplementedError
    @abstractmethod
    def parameter_cost(self, model, component): raise NotImplementedError
    def inventory(self, model): return [self.describe_component(model, c) for c in self.discover_components(model)]
    @contextmanager
    def ablate_many(self, model, components):
        with ExitStack() as stack:
            for component in components: stack.enter_context(self.ablate(model, component))
            yield

def _zero_output(output):
    if hasattr(output, "shape"): return output * 0
    if isinstance(output, tuple): return tuple(_zero_output(item) for item in output)
    if isinstance(output, list): return [_zero_output(item) for item in output]
    return output

class TorchHookProfiler(ModelProfiler):
    def __init__(self, component_types=("transformer_block", "decoder_group", "mlp_group"), mlp_group_size=256): self.component_types = tuple(component_types); self.mlp_group_size = mlp_group_size
    def discover_components(self, model):
        components = []
        for index, module in enumerate(getattr(getattr(model, "pretrained", None), "blocks", [])):
            components.append(self._spec(model, module, f"pretrained.blocks.{index}", "transformer_block", index))
            attention = getattr(module, "attn", None)
            mlp = getattr(module, "mlp", None)
            if attention is not None:
                components.append(self._spec(model, attention, f"pretrained.blocks.{index}.attn", "attention_module", index))
                heads = int(getattr(attention, "num_heads", 0) or 0)
                if "attention_head" in self.component_types and heads:
                    for head in range(heads):
                        components.append(self._spec(model, attention, f"pretrained.blocks.{index}.attn", "attention_head", index, head, {"head_count": heads, "head_index": head}))
            if mlp is not None:
                fc1 = getattr(mlp, "fc1", None); hidden = int(getattr(fc1, "out_features", 0) or 0)
                if "mlp_group" in self.component_types and hidden:
                    for group, start in enumerate(range(0, hidden, self.mlp_group_size)):
                        end = min(hidden, start + self.mlp_group_size)
                        per_group = (getattr(fc1, "in_features", 0) + 1) * (end-start) + (getattr(getattr(mlp, "fc2", None), "out_features", 0) + 1) * (end-start)
                        components.append(self._spec(model, getattr(mlp, "fc1", mlp), f"pretrained.blocks.{index}.mlp.fc1", "mlp_group", index, group, {"start": start, "end": end, "hidden_size": hidden, "parameter_attribution": per_group}))
        head = getattr(model, "depth_head", None)
        for name in ("refinenet1", "refinenet2", "refinenet3", "refinenet4"):
            module = getattr(getattr(head, "scratch", None), name, None)
            if module is not None: components.append(self._spec(model, module, f"depth_head.scratch.{name}", "decoder_group"))
        return [component for component in components if component.component_type in self.component_types]
    def _spec(self, root, module, path, component_type, index=None, group=None, metadata=None):
        metadata = {"module_class": module.__class__.__name__, "maskable": True, "physically_removable": component_type == "transformer_block", **(metadata or {})}
        count = metadata.get("parameter_attribution", sum(parameter.numel() for parameter in module.parameters()))
        return ComponentSpec(f"{path}[{group}]" if group is not None else path, component_type, path, index, group, count, metadata=metadata)
    def describe_component(self, model, component): return component.to_dict()
    def parameter_cost(self, model, component): return component.parameter_count_estimate
    @contextmanager
    def ablate(self, model, component):
        module = model
        for part in component.module_path.split("."):
            module = module[int(part)] if part.isdigit() else getattr(module, part)
        def mask(output):
            import torch
            if component.component_type == "transformer_block": return _inputs[0] if False else output
            if not hasattr(output, "shape"): return _zero_output(output)
            if component.component_type == "mlp_group":
                start, end = component.metadata["start"], component.metadata["end"]; result = output.clone(); result[..., start:end] = 0; return result
            if component.component_type == "attention_head":
                heads = component.metadata["head_count"]; width = output.shape[-1] // heads; start = component.metadata["head_index"] * width; result = output.clone(); result[..., start:start+width] = 0; return result
            return _zero_output(output)
        def hook(_module, _inputs, output):
            if component.component_type == "transformer_block": return _inputs[0]
            return mask(output)
        handle = module.register_forward_hook(hook)
        try: yield
        finally: handle.remove()

def greedy_runtime_ablation(profiler, model, components, evaluate_candidate, requirements, max_steps=20):
    """Greedily keep reversible component removals that pass the contract."""
    active, steps = list(components), []; removed = []
    for _ in range(max_steps):
        candidates = []
        for component in active:
            trial = removed + [component]
            metrics = evaluate_candidate(trial)
            passed = all(requirement.check(metrics, metrics)[0] for requirement in requirements)
            if passed: candidates.append((component, metrics))
        if not candidates: break
        component, metrics = max(candidates, key=lambda pair: pair[0].parameter_count_estimate or 0); removed.append(component); active.remove(component); steps.append({"component": component.to_dict(), "metrics": metrics, "estimated_parameters_removed": sum(item.parameter_count_estimate or 0 for item in removed)})
    return steps
