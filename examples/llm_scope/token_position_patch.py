"""Token-position-specific residual activation patching for Qwen."""
import argparse
import json
from pathlib import Path

from .activation_patch import PATCH_PAIRS, module_for


def patch_positions(output, clean, positions):
    if isinstance(output, tuple):
        first = output[0].clone()
        first[:, positions] = clean[:, positions]
        return (first, *output[1:])
    patched = output.clone()
    patched[:, positions] = clean[:, positions]
    return patched


def prompt_regions(tokenizer, prompt):
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids
    tokens = tokenizer.convert_ids_to_tokens(ids[0])
    user = next(i for i, token in enumerate(tokens) if token == 'user')
    end = next(i for i in range(user + 1, len(tokens)) if 'im_end' in tokens[i])
    content_start = user + 2
    return ids, {
        'expression': list(range(content_start, next(i for i in range(content_start, end) if 'Return' in tokens[i]))),
        'instruction': list(range(next(i for i in range(content_start, end) if 'Return' in tokens[i]), end)),
        'last_prompt_token': [end - 1],
        'all_prompt': list(range(end)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='results/llm_scope_v2_path/token_position_patching.json')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype='auto', local_files_only=True).to(device).eval()

    def encoded(prompt, answer):
        ids, regions = prompt_regions(tokenizer, prompt)
        answer_ids = tokenizer(answer, return_tensors='pt', add_special_tokens=False).input_ids
        return torch.cat([ids, answer_ids], dim=1).to(device), ids.shape[1], regions

    def score(ids, prefix):
        with torch.no_grad(): logits = model(input_ids=ids).logits[:, :-1]
        target = ids[:, 1:]
        values = logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        return float(values[:, prefix - 1:].mean().item())

    results = []
    for component in ('model.layers[4]', 'model.layers[10]'):
        module = module_for(model, component)
        for pair in PATCH_PAIRS:
            clean, clean_prefix, clean_regions = encoded(pair['clean'], pair['answer'])
            corrupt, corrupt_prefix, corrupt_regions = encoded(pair['corrupt'], pair['answer'])
            if clean_prefix != corrupt_prefix: continue
            for region_name in ('expression', 'instruction', 'last_prompt_token', 'all_prompt'):
                positions = clean_regions[region_name]
                captured = {}

                def capture(_module, _inputs, output):
                    captured['clean'] = output[0].detach() if isinstance(output, tuple) else output.detach()

                handle = module.register_forward_hook(capture)
                with torch.no_grad(): model(input_ids=clean)
                handle.remove()
                clean_score = score(clean, clean_prefix)
                corrupt_score = score(corrupt, corrupt_prefix)

                def patch(_module, _inputs, output):
                    return patch_positions(output, captured['clean'], positions)

                handle = module.register_forward_hook(patch)
                patched_score = score(corrupt, corrupt_prefix)
                handle.remove()
                denominator = clean_score - corrupt_score
                recovery = (patched_score - corrupt_score) / denominator if abs(denominator) > 1e-9 else None
                results.append({'component': component, 'region': region_name, 'clean_prompt': pair['clean'], 'corrupted_prompt': pair['corrupt'], 'clean_logprob': clean_score, 'corrupted_logprob': corrupt_score, 'patched_logprob': patched_score, 'recovery_fraction': recovery, 'evidence_status': 'measured_token_position_activation_intervention'})
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'results': results, 'evidence_status': 'measured_token_position_activation_intervention'}, indent=2, sort_keys=True), encoding='utf-8')
    print('saved', output, 'interventions', len(results), flush=True)


if __name__ == '__main__': main()
