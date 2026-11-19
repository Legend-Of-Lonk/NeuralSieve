"""Pilot search over physically removable 32-neuron Qwen MLP slices."""
import argparse, json
from pathlib import Path

from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--layers', default='0,1,2,3,4,10')
    p.add_argument('--unit-size', type=int, default=32)
    p.add_argument('--screen-limit', type=int, default=96)
    p.add_argument('--promote', type=int, default=12)
    p.add_argument('--max-new-tokens', type=int, default=24)
    p.add_argument('--output', default='results/llm_scope_v2_fine_granularity')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA was requested but is unavailable')
    layers = [int(x) for x in a.layers.split(',') if x.strip()]
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype='auto', local_files_only=True).to(device).eval()
    materializer = QwenMaterializer(); evaluator = ArithmeticScopeEvaluator()
    screen_prompts = EXPANDED_PROMPTS[:4]

    def run(candidate, prompts, max_new_tokens=a.max_new_tokens):
        outputs = []
        for sample in prompts:
            text = tokenizer.apply_chat_template([{'role': 'user', 'content': sample['prompt']}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(text, return_tensors='pt').to(device)
            with torch.no_grad():
                generated = candidate.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
            outputs.append(tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip())
        return outputs

    references_screen = run(model, screen_prompts)
    references_full = run(model, EXPANDED_PROMPTS)
    baseline_screen = evaluator.evaluate(references_screen, references_screen, screen_prompts)
    baseline_full = evaluator.evaluate(references_full, references_full, EXPANDED_PROMPTS)
    before = sum(p.numel() for p in model.parameters())
    components = materializer.discover_fine_mlp_components(model, layers=layers, unit_size=a.unit_size)
    records = []
    for component in components[:a.screen_limit]:
        try:
            altered, cost = materializer.materialize(model, [component])
            metrics = evaluator.evaluate(references_screen, run(altered, screen_prompts), screen_prompts)
            records.append({'component': component, 'screen_metrics': metrics, 'materialization': cost, 'evidence_status': 'screening_directly_measured'})
            print(component, round(metrics['evaluator_quality'], 3), round(cost['compression_fraction'] * 100, 3), flush=True)
        except (ValueError, RuntimeError) as exc:
            records.append({'component': component, 'error': f'{type(exc).__name__}: {exc}', 'evidence_status': 'materialization_failed'})
    viable = sorted([r for r in records if 'screen_metrics' in r], key=lambda r: (r['screen_metrics']['evaluator_quality'], r['materialization']['compression_fraction']), reverse=True)[:a.promote]
    promoted = []
    for record in viable:
        altered, cost = materializer.materialize(model, [record['component']])
        metrics = evaluator.evaluate(references_full, run(altered, EXPANDED_PROMPTS), EXPANDED_PROMPTS)
        promoted.append({'component': record['component'], 'screen_metrics': record['screen_metrics'], 'full_metrics': metrics, 'materialization': cost, 'evidence_status': 'full_directly_measured_expanded_prompt_set'})
        print('PROMOTED', record['component'], round(metrics['evaluator_quality'], 3), flush=True)
    output = Path(a.output); output.mkdir(parents=True, exist_ok=True)
    payload = {'model': a.model, 'unit_size': a.unit_size, 'layers': layers, 'parameter_count_before': before, 'baseline_screen': baseline_screen, 'baseline_full': baseline_full, 'screened': records, 'promoted': promoted, 'evidence_status': 'physical_fine_granularity_pilot'}
    (output / 'fine_granularity.json').write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    print('saved', output / 'fine_granularity.json', 'screened', len(records), 'promoted', len(promoted), flush=True)


if __name__ == '__main__':
    main()
