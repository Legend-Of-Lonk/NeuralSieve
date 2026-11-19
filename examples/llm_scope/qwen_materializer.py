"""Physical Qwen2-family materialization for the scoped LLM experiment."""
import copy, re
import torch
from torch import nn

class QwenMaterializer:
    def discover_components(self, model):
        layers=model.model.layers; result=[]
        for i,layer in enumerate(layers):
            result.append(f'model.layers[{i}]')
            attention=layer.self_attn; kv=int(getattr(model.config,'num_key_value_heads',2));
            for group in range(kv): result.append(f'model.layers[{i}].self_attn.group[{group}]')
            hidden=layer.mlp.gate_proj.out_features
            for group in range((hidden+255)//256): result.append(f'model.layers[{i}].mlp.group[{group}]')
        return result

    def discover_fine_mlp_components(self, model, layers=None, unit_size=32):
        """Discover physically removable fine MLP slices.

        Qwen2's gated FFN has matching intermediate dimensions in gate_proj,
        up_proj, and down_proj. Removing the same intermediate slice from all
        three projections preserves tensor compatibility while exposing a
        finer unit than the historical 256-neuron groups.
        """
        if unit_size <= 0:
            raise ValueError('unit_size must be positive')
        selected = set(range(len(model.model.layers))) if layers is None else set(layers)
        result = []
        for i, layer in enumerate(model.model.layers):
            if i not in selected:
                continue
            hidden = int(layer.mlp.gate_proj.out_features)
            for start in range(0, hidden, unit_size):
                result.append(f'model.layers[{i}].mlp.unit{unit_size}[{start // unit_size}]')
        return result

    @staticmethod
    def _linear(linear, outputs=None, inputs=None):
        outputs=list(range(linear.out_features)) if outputs is None else list(outputs); inputs=list(range(linear.in_features)) if inputs is None else list(inputs); new=nn.Linear(len(inputs),len(outputs),bias=linear.bias is not None).to(linear.weight.device,linear.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(linear.weight[outputs][:,inputs]);
            if linear.bias is not None: new.bias.copy_(linear.bias[outputs])
        return new

    def materialize(self, model, component_ids):
        result=copy.deepcopy(model); layers=result.model.layers; ids=set(component_ids); whole={int(re.search(r'layers\[(\d+)\]',x).group(1)) for x in ids if '.self_attn.' not in x and '.mlp.' not in x}
        for i in sorted(whole,reverse=True): del layers[i]
        grouped={}
        for x in ids:
            m=re.search(r'layers\[(\d+)\]',x)
            if not m or int(m.group(1)) in whole: continue
            source=int(m.group(1)); target=source-sum(v<source for v in whole); grouped.setdefault(target,[]).append(x)
        for i,parts in grouped.items():
            layer=layers[i]; attention=layer.self_attn; groups=[int(re.search(r'group\[(\d+)\]',x).group(1)) for x in parts if '.self_attn.group[' in x]; mlp_groups=[int(re.search(r'group\[(\d+)\]',x).group(1)) for x in parts if '.mlp.group[' in x]; fine_units=[]
            for x in parts:
                match=re.search(r'\.mlp\.unit(\d+)\[(\d+)\]',x)
                if match: fine_units.append((int(match.group(1)),int(match.group(2))))
            if groups:
                kv=int(getattr(result.config,'num_key_value_heads',2)); heads=int(getattr(result.config,'num_attention_heads',14)); per=heads//kv; keep_groups=[g for g in range(kv) if g not in set(groups)]
                if not keep_groups: raise ValueError('cannot remove every attention group')
                width=attention.head_dim; qkeep=[i for g in keep_groups for h in range(g*per,(g+1)*per) for i in range(h*width,(h+1)*width)]; kvkeep=[i for g in keep_groups for i in range(g*width,(g+1)*width)]
                attention.q_proj=self._linear(attention.q_proj,qkeep); attention.k_proj=self._linear(attention.k_proj,kvkeep); attention.v_proj=self._linear(attention.v_proj,kvkeep); attention.o_proj=self._linear(attention.o_proj,inputs=qkeep); attention.num_key_value_groups=per
            if mlp_groups or fine_units:
                removed=set()
                for group in mlp_groups:
                    removed.update(range(group * 256, min((group + 1) * 256, layer.mlp.gate_proj.out_features)))
                for unit_size, unit_index in fine_units:
                    removed.update(range(unit_index * unit_size, min((unit_index + 1) * unit_size, layer.mlp.gate_proj.out_features)))
                keep=[j for j in range(layer.mlp.gate_proj.out_features) if j not in removed]
                if not keep: raise ValueError('cannot remove every FFN intermediate unit')
                layer.mlp.gate_proj=self._linear(layer.mlp.gate_proj,keep); layer.mlp.up_proj=self._linear(layer.mlp.up_proj,keep); layer.mlp.down_proj=self._linear(layer.mlp.down_proj,inputs=keep)
        before=sum(p.numel() for p in model.parameters()); after=sum(p.numel() for p in result.parameters()); return result.eval(), {'physical_pruning_status':'physically_materialized','materializer':'QwenMaterializer','removed_components':list(component_ids),'parameter_count_before':before,'parameter_count_after':after,'parameter_equivalent_removed':before-after,'compression_fraction':(before-after)/before}
