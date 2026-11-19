"""Group-level activation patching for selected Qwen attention/MLP groups."""
import argparse
import json
from pathlib import Path

from .activation_patch import PATCH_PAIRS
from .token_position_patch import prompt_regions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='results/llm_scope_v2_path/group_activation_patching.json')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--layers', default='4,10')
    p.add_argument('--mlp-groups', default='0,1,2,3')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype='auto', local_files_only=True).to(device).eval()
    layers = [int(value) for value in a.layers.split(',')]
    mlp_groups = [int(value) for value in a.mlp_groups.split(',')]

    def encoded(prompt, answer):
        text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids
        answer_ids = tokenizer(answer, return_tensors='pt', add_special_tokens=False).input_ids
        regions = prompt_regions(tokenizer, prompt)[1]
        return torch.cat([ids, answer_ids], dim=1).to(device), ids.shape[1], regions['expression']

    def score(ids, prefix):
        with torch.no_grad(): logits = model(input_ids=ids).logits[:, :-1]
        target = ids[:, 1:]
        values = logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return float(values[:, prefix - 1:].mean().item())

    def patch_tensor(output, clean, positions, start, end):
        patched = output.clone()
        patched[:, positions, start:end] = clean[:, positions, start:end]
        return patched

    results = []
    for layer_index in layers:
        layer = model.model.layers[layer_index]
        hidden = int(model.config.hidden_size)
        heads = int(model.config.num_attention_heads)
        kv_heads = int(model.config.num_key_value_heads)
        head_dim = int(layer.self_attn.head_dim)
        heads_per_group = heads // kv_heads
        for kind, group_ids in (('attention_group', range(kv_heads)), ('mlp_group', mlp_groups)):
            for group in group_ids:
                component = f'model.layers[{layer_index}].{kind}[{group}]'
                target_module = layer.self_attn.o_proj if kind == 'attention_group' else layer.mlp.down_proj
                if kind == 'attention_group':
                    start, end = group * heads_per_group * head_dim, (group + 1) * heads_per_group * head_dim
                else:
                    start, end = group * 256, min((group + 1) * 256, layer.mlp.down_proj.in_features)
                for pair in PATCH_PAIRS:
                    clean, clean_prefix, positions = encoded(pair['clean'], pair['answer'])
                    corrupt, corrupt_prefix, corrupt_positions = encoded(pair['corrupt'], pair['answer'])
                    if clean_prefix != corrupt_prefix or positions != corrupt_positions: continue
                    captured = {}

                    def capture(_module, inputs):
                        captured['clean'] = inputs[0].detach()

                    handle = target_module.register_forward_pre_hook(capture)
                    with torch.no_grad(): model(input_ids=clean)
                    handle.remove()
                    clean_score = score(clean, clean_prefix)
                    corrupt_score = score(corrupt, corrupt_prefix)

                    def patch(_module, inputs):
                        return (patch_tensor(inputs[0], captured['clean'], positions, start, end), *inputs[1:])

                    handle = target_module.register_forward_pre_hook(patch)
                    patched_score = score(corrupt, corrupt_prefix)
                    handle.remove()
                    denominator = clean_score - corrupt_score
                    recovery = (patched_score - corrupt_score) / denominator if abs(denominator) > 1e-9 else None
                    results.append({'component': component, 'layer': layer_index, 'group': group, 'kind': kind, 'region': 'expression', 'clean_prompt': pair['clean'], 'corrupted_prompt': pair['corrupt'], 'clean_logprob': clean_score, 'corrupted_logprob': corrupt_score, 'patched_logprob': patched_score, 'recovery_fraction': recovery, 'evidence_status': 'measured_group_token_activation_intervention'})
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'results': results, 'evidence_status': 'measured_group_token_activation_intervention'}, indent=2, sort_keys=True), encoding='utf-8')
    print('saved', output, 'interventions', len(results), flush=True)


if __name__ == '__main__': main()
