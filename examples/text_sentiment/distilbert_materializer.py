"""Fine-grained physical DistilBERT materialization."""
import copy, re
import torch
from torch import nn

class DistilBERTMaterializer:
    def discover_components(self, model):
        atoms=[]; layers=model.distilbert.transformer.layer
        for layer in range(len(layers)):
            atoms.append(f'distilbert.transformer.layer[{layer}]')
            for head in range(layers[layer].attention.n_heads): atoms.append(f'distilbert.transformer.layer[{layer}].attention.head[{head}]')
            groups=layers[layer].ffn.lin1.out_features//256
            for group in range(groups): atoms.append(f'distilbert.transformer.layer[{layer}].ffn.group[{group}]')
        return atoms

    @staticmethod
    def _slice_linear(linear, output_indices=None, input_indices=None):
        output_indices=list(range(linear.out_features)) if output_indices is None else list(output_indices); input_indices=list(range(linear.in_features)) if input_indices is None else list(input_indices)
        new=nn.Linear(len(input_indices),len(output_indices),bias=linear.bias is not None).to(linear.weight.device,linear.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(linear.weight[output_indices][:,input_indices]);
            if linear.bias is not None: new.bias.copy_(linear.bias[output_indices])
        return new

    def materialize(self, model, component_ids):
        result=copy.deepcopy(model); layers=result.distilbert.transformer.layer; ids=set(component_ids)
        whole={int(re.search(r'layer\[(\d+)\]',x).group(1)) for x in ids if '.attention.' not in x and '.ffn.' not in x}
        for index in sorted(whole,reverse=True): del layers[index]
        grouped={}
        for component in ids:
            match=re.search(r'layer\[(\d+)\]',component)
            if not match or int(match.group(1)) in whole: continue
            source=int(match.group(1)); target=source-sum(removed<source for removed in whole); grouped.setdefault(target,[]).append(component)
        for layer_index, components in grouped.items():
            layer=layers[layer_index]; head_ids=[int(re.search(r'head\[(\d+)\]',x).group(1)) for x in components if '.attention.head[' in x]; group_ids=[int(re.search(r'group\[(\d+)\]',x).group(1)) for x in components if '.ffn.group[' in x]
            if head_ids:
                attention=layer.attention; keep_heads=[head for head in range(attention.n_heads) if head not in set(head_ids)]
                if not keep_heads: raise ValueError(f'cannot remove every attention head in layer {layer_index}')
                width=attention.dim//attention.n_heads; keep=[i for head in keep_heads for i in range(head*width,(head+1)*width)]
                attention.q_lin=self._slice_linear(attention.q_lin,keep); attention.k_lin=self._slice_linear(attention.k_lin,keep); attention.v_lin=self._slice_linear(attention.v_lin,keep); attention.out_lin=self._slice_linear(attention.out_lin,input_indices=keep); attention.n_heads=len(keep_heads)
            if group_ids:
                ffn=layer.ffn; keep=[i for i in range(ffn.lin1.out_features) if i//256 not in set(group_ids)]
                if not keep: raise ValueError(f'cannot remove every FFN group in layer {layer_index}')
                ffn.lin1=self._slice_linear(ffn.lin1,keep); ffn.lin2=self._slice_linear(ffn.lin2,input_indices=keep)
        before=sum(p.numel() for p in model.parameters()); after=sum(p.numel() for p in result.parameters())
        return result.eval(), {'physical_pruning_status':'physically_materialized','materializer':'DistilBERTMaterializer','removed_components':list(component_ids),'parameter_count_before':before,'parameter_count_after':after,'parameter_equivalent_removed':before-after,'compression_fraction':(before-after)/before}
