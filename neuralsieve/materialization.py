"""Physical model materialization primitives."""
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class MaterializationResult:
    source_model_id: str
    materialized_model_id: str
    removed_components: list
    physical_pruning_status: str
    parameter_count_before: int | None
    parameter_count_after: int | None
    checkpoint_path: str | None = None
    provenance: dict | None = None

    def to_dict(self):
        return asdict(self)


class ModelMaterializer(ABC):
    """Architecture-specific interface for physical structural reduction."""

    @abstractmethod
    def materialize(self, model, component_ids, source_model_id="unknown"):
        raise NotImplementedError

    def save(self, model, path, metadata=None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("saving a materialized PyTorch model requires torch") from exc
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "metadata": metadata or {}}, path)
        return path


class DAV2BlockMaterializer(ModelMaterializer):
    """Physically remove whole DAV2 transformer blocks."""

    prefix = "pretrained.blocks."

    def materialize(self, model, component_ids, source_model_id="dav2"):
        try:
            import torch.nn as nn
        except ImportError as exc:
            raise RuntimeError("DAV2 materialization requires torch") from exc
        component_ids = tuple(sorted(set(component_ids)))
        indices = []
        for component_id in component_ids:
            suffix = component_id.removeprefix(self.prefix)
            if suffix == component_id or not suffix.isdigit():
                raise ValueError(f"DAV2 physical materialization only supports whole blocks: {component_id}")
            indices.append(int(suffix))
        blocks = getattr(getattr(model, "pretrained", None), "blocks", None)
        if blocks is None:
            raise ValueError("model does not expose pretrained.blocks")
        if any(index >= len(blocks) for index in indices):
            raise IndexError("requested DAV2 block is outside the model block range")
        materialized = deepcopy(model)
        materialized.pretrained.blocks = nn.ModuleList([block for index, block in enumerate(materialized.pretrained.blocks) if index not in indices])
        self._remap_intermediate_layers(materialized, set(indices), len(blocks))
        before = sum(parameter.numel() for parameter in model.parameters())
        after = sum(parameter.numel() for parameter in materialized.parameters())
        result = MaterializationResult(source_model_id, f"{source_model_id}-without-{'-'.join(str(index) for index in indices) or 'none'}", list(component_ids), "physically_materialized", before, after, provenance={"materializer": self.__class__.__name__, "component_type": "transformer_block"})
        return materialized, result

    @staticmethod
    def _remap_intermediate_layers(model, removed, original_count):
        """Keep DAV2's fixed number of feature taps after block surgery."""
        layer_indices = getattr(model, "intermediate_layer_idx", None)
        encoder = getattr(model, "encoder", None)
        if not isinstance(layer_indices, dict) or encoder not in layer_indices:
            return
        retained = [index for index in range(original_count) if index not in removed]
        if not retained:
            raise ValueError("cannot materialize a DAV2 model without any transformer blocks")
        remapped = []
        used = set()
        for target in layer_indices[encoder]:
            available = [index for index in retained if index not in used]
            if not available:
                raise ValueError("not enough surviving DAV2 blocks for the requested intermediate feature taps")
            source = min(available, key=lambda index: (abs(index-target), index))
            used.add(source)
            remapped.append(sum(index < source for index in retained))
        layer_indices[encoder] = remapped


class DAV2StructuredMaterializer(DAV2BlockMaterializer):
    """Materialize DAV2 reductions below whole-block granularity."""

    def materialize_mlp_groups(self, model, component_ids, source_model_id="dav2"):
        """Remove whole profiler-defined MLP groups from one or more blocks."""
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise RuntimeError("DAV2 MLP materialization requires torch") from exc
        materialized = deepcopy(model)
        grouped = {}
        for component_id in sorted(set(component_ids)):
            prefix = "pretrained.blocks."
            if not component_id.startswith(prefix) or ".mlp.fc1[" not in component_id:
                raise ValueError(f"not a DAV2 MLP-group component: {component_id}")
            block_text, group_text = component_id[len(prefix):].split(".mlp.fc1[")
            grouped.setdefault(int(block_text), []).append(int(group_text.rstrip("]")))
        for block_index, groups in grouped.items():
            mlp = materialized.pretrained.blocks[block_index].mlp
            fc1, fc2 = mlp.fc1, mlp.fc2
            group_size = 256
            removed = set(groups)
            keep = [index for index in range(fc1.out_features) if index // group_size not in removed]
            if not keep:
                raise ValueError(f"cannot remove every MLP group from block {block_index}")
            new_fc1 = nn.Linear(fc1.in_features, len(keep), bias=fc1.bias is not None).to(fc1.weight.device, fc1.weight.dtype)
            new_fc2 = nn.Linear(len(keep), fc2.out_features, bias=fc2.bias is not None).to(fc2.weight.device, fc2.weight.dtype)
            with torch.no_grad():
                new_fc1.weight.copy_(fc1.weight[keep]);
                if fc1.bias is not None: new_fc1.bias.copy_(fc1.bias[keep])
                new_fc2.weight.copy_(fc2.weight[:, keep]);
                if fc2.bias is not None: new_fc2.bias.copy_(fc2.bias)
            mlp.fc1, mlp.fc2 = new_fc1, new_fc2
        before = sum(parameter.numel() for parameter in model.parameters()); after = sum(parameter.numel() for parameter in materialized.parameters())
        result = MaterializationResult(source_model_id, f"{source_model_id}-mlp-reduced", list(sorted(set(component_ids))), "physically_materialized", before, after, provenance={"materializer": self.__class__.__name__, "component_type": "mlp_group", "group_size": 256})
        return materialized, result

    def materialize_components(self, model, component_ids, source_model_id="dav2"):
        """Materialize a mixed whole-block/MLP-group candidate."""
        component_ids = tuple(sorted(set(component_ids)))
        block_ids = [component_id for component_id in component_ids if ".mlp.fc1[" not in component_id]
        mlp_ids = [component_id for component_id in component_ids if ".mlp.fc1[" in component_id]
        removed_blocks = {int(component_id.split(".blocks.", 1)[1]) for component_id in block_ids}
        mlp_blocks = {int(component_id.split(".blocks.", 1)[1].split(".mlp.fc1", 1)[0]) for component_id in mlp_ids}
        if removed_blocks & mlp_blocks:
            raise ValueError("a candidate cannot remove a block and shrink its MLP simultaneously")
        materialized, block_result = self.materialize(model, block_ids, source_model_id) if block_ids else (deepcopy(model), None)
        if mlp_ids:
            # MLP component IDs are expressed in the source model's coordinate
            # system. Whole-block surgery compacts ModuleList, so translate
            # surviving source indices before applying the finer reduction.
            compacted_mlp_ids = []
            for component_id in mlp_ids:
                block_text, group_text = component_id[len(self.prefix):].split(".mlp.fc1[")
                source_index = int(block_text)
                compacted_index = source_index - sum(removed < source_index for removed in removed_blocks)
                compacted_mlp_ids.append(f"{self.prefix}{compacted_index}.mlp.fc1[{group_text}")
            materialized, mlp_result = self.materialize_mlp_groups(materialized, compacted_mlp_ids, source_model_id)
        else:
            mlp_result = None
        before = sum(parameter.numel() for parameter in model.parameters())
        after = sum(parameter.numel() for parameter in materialized.parameters())
        result = MaterializationResult(source_model_id, f"{source_model_id}-structured", list(component_ids), "physically_materialized", before, after, provenance={"materializer": self.__class__.__name__, "component_types": ["transformer_block"] * bool(block_ids) + ["mlp_group"] * bool(mlp_ids)})
        return materialized, result
