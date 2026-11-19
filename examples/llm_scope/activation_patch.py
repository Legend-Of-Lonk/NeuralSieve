"""Small causal activation-patching pilot for selected Qwen components."""
import argparse
import json
import re
from pathlib import Path


PATCH_PAIRS = [
    {'clean': 'Calculate 17 + 25. Return only the integer result.', 'corrupt': 'Calculate 17 + 26. Return only the integer result.', 'answer': '42'},
    {'clean': 'Calculate 144 / 12. Return only the integer result.', 'corrupt': 'Calculate 144 / 13. Return only the integer result.', 'answer': '12'},
    {'clean': 'Calculate 9 * 8. Return only the integer result.', 'corrupt': 'Calculate 9 * 7. Return only the integer result.', 'answer': '72'},
    {'clean': 'Calculate 100 - 37. Return only the integer result.', 'corrupt': 'Calculate 100 - 38. Return only the integer result.', 'answer': '63'},
    {'clean': 'Calculate 23 + 19. Return only the integer result.', 'corrupt': 'Calculate 23 + 20. Return only the integer result.', 'answer': '42'},
    {'clean': 'Calculate 88 - 37. Return only the integer result.', 'corrupt': 'Calculate 88 - 38. Return only the integer result.', 'answer': '51'},
    {'clean': 'Calculate 7 * 9. Return only the integer result.', 'corrupt': 'Calculate 7 * 8. Return only the integer result.', 'answer': '63'},
    {'clean': 'Calculate 256 / 16. Return only the integer result.', 'corrupt': 'Calculate 256 / 15. Return only the integer result.', 'answer': '16'},
]


def module_for(model, component):
    match = re.search(r'layers\[(\d+)\]', component)
    if not match:
        raise ValueError(f'unsupported component: {component}')
    layer = model.model.layers[int(match.group(1))]
    if '.self_attn' in component:
        return layer.self_attn
    if '.mlp' in component:
        return layer.mlp
    return layer


def patch_output(output, clean, prefix_length):
    if isinstance(output, tuple):
        first = output[0].clone()
        first[:, :prefix_length] = clean[:, :prefix_length]
        return (first, *output[1:])
    patched = output.clone()
    patched[:, :prefix_length] = clean[:, :prefix_length]
    return patched


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--conditional', default='results/llm_scope_v2_conditional/conditional_probes.json')
    p.add_argument('--output', default='results/llm_scope_v2_path/activation_patching.json')
    p.add_argument('--top', type=int, default=4)
    p.add_argument('--components', default='model.layers[4],model.layers[4].self_attn,model.layers[4].mlp,model.layers[10],model.layers[10].self_attn,model.layers[10].mlp')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA was requested but is unavailable')
    conditional = json.loads(Path(a.conditional).read_text(encoding='utf-8'))
    components = [component.strip() for component in a.components.split(',') if component.strip()]
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype='auto', local_files_only=True).to(device).eval()

    def encoded(prompt, answer):
        prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
        prefix_ids = tokenizer(prefix, return_tensors='pt', add_special_tokens=False).input_ids
        answer_ids = tokenizer(answer, return_tensors='pt', add_special_tokens=False).input_ids
        return torch.cat([prefix_ids, answer_ids], dim=1).to(device), prefix_ids.shape[1]

    def answer_score(input_ids, prefix_length):
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits[:, :-1]
        target = input_ids[:, 1:]
        log_probs = logits.log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
        answer_scores = log_probs[:, prefix_length - 1:]
        return float(answer_scores.mean().item())

    results = []
    for component in components:
        module = module_for(model, component)
        for pair in PATCH_PAIRS:
            clean_ids, clean_prefix = encoded(pair['clean'], pair['answer'])
            corrupt_ids, corrupt_prefix = encoded(pair['corrupt'], pair['answer'])
            if clean_prefix != corrupt_prefix:
                continue
            captured = {}

            def capture(_module, _inputs, output):
                captured['clean'] = output[0].detach() if isinstance(output, tuple) else output.detach()

            handle = module.register_forward_hook(capture)
            _ = model(input_ids=clean_ids)
            handle.remove()
            clean_score = answer_score(clean_ids, clean_prefix)
            corrupt_score = answer_score(corrupt_ids, corrupt_prefix)

            def patch(_module, _inputs, output):
                return patch_output(output, captured['clean'], corrupt_prefix)

            handle = module.register_forward_hook(patch)
            patched_score = answer_score(corrupt_ids, corrupt_prefix)
            handle.remove()
            denominator = clean_score - corrupt_score
            recovery = (patched_score - corrupt_score) / denominator if abs(denominator) > 1e-9 else None
            results.append({'component': component, 'clean_prompt': pair['clean'], 'corrupted_prompt': pair['corrupt'], 'clean_answer': pair['answer'], 'clean_logprob': clean_score, 'corrupted_logprob': corrupt_score, 'patched_logprob': patched_score, 'recovery_fraction': recovery, 'evidence_status': 'measured_activation_intervention'})
            print(component, round(recovery, 3) if recovery is not None else 'unavailable', flush=True)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'components': components, 'results': results, 'evidence_status': 'measured_activation_intervention'}, indent=2, sort_keys=True), encoding='utf-8')
    print('saved', output, 'interventions', len(results), flush=True)


if __name__ == '__main__':
    main()
