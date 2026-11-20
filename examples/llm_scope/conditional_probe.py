"""Directly re-profile selected Qwen components from damaged model states."""
import argparse
import json
from pathlib import Path

from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


EXPANDED_PROMPTS = [
    {'prompt': 'Calculate 17 + 25. Return only the integer result.', 'answer': 42},
    {'prompt': 'Calculate 144 / 12. Return only the integer result.', 'answer': 12},
    {'prompt': 'Calculate 9 * 8. Return only the integer result.', 'answer': 72},
    {'prompt': 'Calculate 100 - 37. Return only the integer result.', 'answer': 63},
    {'prompt': 'Calculate 23 + 19. Return only the integer result.', 'answer': 42},
    {'prompt': 'Calculate 88 - 37. Return only the integer result.', 'answer': 51},
    {'prompt': 'Calculate 7 * 9. Return only the integer result.', 'answer': 63},
    {'prompt': 'Calculate 256 / 16. Return only the integer result.', 'answer': 16},
    {'prompt': 'Calculate 19 + 24. Return only the integer result.', 'answer': 43},
    {'prompt': 'Calculate 100 - 58. Return only the integer result.', 'answer': 42},
    {'prompt': 'Calculate 12 * 12. Return only the integer result.', 'answer': 144},
    {'prompt': 'Calculate 81 / 9. Return only the integer result.', 'answer': 9},
    {'prompt': 'Calculate 305 + 47. Return only the integer result.', 'answer': 352},
    {'prompt': 'Calculate 1000 - 1. Return only the integer result.', 'answer': 999},
    {'prompt': 'Calculate 15 * 6. Return only the integer result.', 'answer': 90},
    {'prompt': 'Calculate 225 / 15. Return only the integer result.', 'answer': 15},
]
EXPANDED_PROMPTS = [{**prompt, 'scope': 'in_scope'} for prompt in EXPANDED_PROMPTS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--database', default='results/databases/llm_scope_v2.sqlite3')
    p.add_argument('--interactions', default='results/llm_scope_v2_interactions/interaction_pairs.json')
    p.add_argument('--output', default='results/llm_scope_v2_conditional')
    p.add_argument('--top', type=int, default=5)
    p.add_argument('--max-new-tokens', type=int, default=24)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA was requested but is unavailable')
    interactions = json.loads(Path(a.interactions).read_text(encoding='utf-8'))
    positive = sorted(interactions, key=lambda row: row['interaction_residual'], reverse=True)[:a.top]
    negative = sorted(interactions, key=lambda row: row['interaction_residual'])[:a.top]
    selected = []
    seen = set()
    for row in positive + negative:
        key = tuple(sorted((row['component_a'], row['component_b'])))
        if key not in seen:
            seen.add(key)
            selected.append((row, key))
    if not selected:
        raise SystemExit('no interactions available')

    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype='auto', local_files_only=True).to(device).eval()
    materializer = QwenMaterializer()
    evaluator = ArithmeticScopeEvaluator()

    def run(candidate):
        outputs = []
        for sample in EXPANDED_PROMPTS:
            text = tokenizer.apply_chat_template([{'role': 'user', 'content': sample['prompt']}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(text, return_tensors='pt').to(device)
            with torch.no_grad():
                generated = candidate.generate(**encoded, max_new_tokens=a.max_new_tokens, do_sample=False)
            outputs.append(tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip())
        return outputs

    references = run(model)
    baseline = evaluator.evaluate(references, references, EXPANDED_PROMPTS)
    results = []
    for interaction, (left, right) in selected:
        for base, probe in ((left, right), (right, left)):
            damaged, damaged_cost = materializer.materialize(model, [base])
            base_metrics = evaluator.evaluate(references, run(damaged), EXPANDED_PROMPTS)
            conditional, conditional_cost = materializer.materialize(model, [base, probe])
            conditional_metrics = evaluator.evaluate(references, run(conditional), EXPANDED_PROMPTS)
            results.append({
                'base_state_removed': [base],
                'probed_component': probe,
                'source_pair_interaction_residual': interaction['interaction_residual'],
                'baseline_metrics': baseline,
                'damaged_state_metrics': base_metrics,
                'conditional_metrics': conditional_metrics,
                'conditional_importance': base_metrics['evaluator_quality'] - conditional_metrics['evaluator_quality'],
                'absolute_degradation_from_original': baseline['evaluator_quality'] - conditional_metrics['evaluator_quality'],
                'damaged_materialization': damaged_cost,
                'conditional_materialization': conditional_cost,
                'evidence_status': 'directly_measured_conditional_expanded_prompt_set',
            })
            print(base, '->', probe, round(results[-1]['conditional_importance'], 3), flush=True)
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'conditional_probes.json').write_text(json.dumps(results, indent=2, sort_keys=True), encoding='utf-8')
    (output / 'expanded_baseline.json').write_text(json.dumps(baseline, indent=2, sort_keys=True), encoding='utf-8')
    print('saved', output, 'probes', len(results), flush=True)


if __name__ == '__main__':
    main()
