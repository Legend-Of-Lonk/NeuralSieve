"""Progressively promote promising LLM reductions into deeper combinations."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path('results/huggingface_cache').resolve()))

from neuralsieve import ExperimentStore, add_physical_candidate
from .run import PROMPTS
from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


def candidate_id(ids, samples, contract_id):
    configuration = {
        'schema_version': '1.1.0',
        'contract_id': contract_id,
        'sample_count': len(samples),
        'modifications': [
            {'component_id': component, 'modification_type': 'physical_structural_reduction'}
            for component in ids
        ],
    }
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:20]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--database', default='results/databases/llm_scope_model_experiments.sqlite3')
    p.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--top', type=int, default=10, help='atomic seeds to promote')
    p.add_argument('--include-all-layers', action='store_true', help='include every measured whole-layer candidate as a promotion seed')
    p.add_argument('--depth', type=int, default=2, help='maximum number of combined atomic removals')
    p.add_argument('--budget', type=int, default=100, help='maximum new combinations; 0 means all')
    p.add_argument('--max-new-tokens', type=int, default=32)
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--prompt-set', choices=('original', 'expanded'), default='expanded')
    a = p.parse_args()
    if a.depth < 2:
        raise SystemExit('--depth must be at least 2 for promotion')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    samples = EXPANDED_PROMPTS if a.prompt_set == 'expanded' else PROMPTS
    contract_id = 'exact_arithmetic_v2' if a.prompt_set == 'expanded' else 'exact_arithmetic'
    task_id = 'llm_exact_arithmetic_v2' if a.prompt_set == 'expanded' else 'llm_exact_arithmetic'
    device = torch.device('cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA was requested but is unavailable')

    store = ExperimentStore(a.database)
    atomic = []
    for row in store.all():
        metadata = row.get('metadata') or {}
        item = metadata.get('v11_candidate') or {}
        ids = item.get('removed_components') or []
        if len(ids) == 1 and metadata.get('sample_count') == len(samples):
            atomic.append(item)
    atomic = sorted(atomic, key=lambda x: (x.get('evaluator_quality_score', 0), x.get('compression_fraction', 0)), reverse=True)[:a.top]
    seeds = {item['removed_components'][0] for item in atomic}
    if a.include_all_layers:
        for row in store.all():
            item = (row.get('metadata') or {}).get('v11_candidate') or {}
            ids = item.get('removed_components') or []
            if len(ids) == 1 and '.self_attn.' not in ids[0] and '.mlp.' not in ids[0] and metadata.get('sample_count') == len(samples):
                seeds.add(ids[0])
    seeds = sorted(seeds)
    if not seeds:
        raise SystemExit('no atomic candidates found in the database')

    combinations = []
    for size in range(2, a.depth + 1):
        combinations.extend(itertools.combinations(seeds, size))
    combinations = [ids for ids in combinations if not store.has(candidate_id(ids, samples, contract_id))]
    if a.budget > 0:
        combinations = combinations[:a.budget]
    print('promotion seeds:', len(seeds), 'new combinations:', len(combinations), 'device:', device, flush=True)
    if not combinations:
        print('nothing new to promote', flush=True)
        store.close()
        return

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype='auto').to(device).eval()
    materializer = QwenMaterializer()
    evaluator = ArithmeticScopeEvaluator()

    def run(candidate):
        outputs = []
        for sample in samples:
            text = tokenizer.apply_chat_template([{'role': 'user', 'content': sample['prompt']}], tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(text, return_tensors='pt').to(device)
            with torch.no_grad():
                generated = candidate.generate(**encoded, max_new_tokens=a.max_new_tokens, do_sample=False)
            outputs.append(tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip())
        return outputs

    references = run(model)
    before = sum(parameter.numel() for parameter in model.parameters())
    results = []
    failures = []
    for index, ids in enumerate(combinations, 1):
        try:
            altered, materialization = materializer.materialize(model, ids)
        except (ValueError, RuntimeError) as exc:
            failure = {'removed_components': list(ids), 'error': f'{type(exc).__name__}: {exc}', 'evidence_status': 'materialization_failed'}
            failures.append(failure)
            print(index, '/', len(combinations), 'invalid', failure['error'], ids, flush=True)
            continue
            metrics = evaluator.evaluate(references, run(altered), samples)
        item = {
            'removed_components': list(ids),
            'parameter_count_before': before,
            'parameter_count_after': materialization['parameter_count_after'],
            'parameter_equivalent_removed': materialization['parameter_equivalent_removed'],
            'compression_fraction': materialization['compression_fraction'],
            'evaluator_quality_score': metrics['evaluator_quality'],
            'metrics': metrics,
            'physical_materialization': materialization,
        }
        add_physical_candidate(store, item, task_identifier=task_id, contract_id=contract_id, sample_count=len(samples), provenance={'model_architecture': 'qwen2', 'search_origin': 'promoted_combination', 'evaluator_version': evaluator.version, 'prompt_set': a.prompt_set})
        results.append(item)
        print(index, '/', len(combinations), round(metrics['evaluator_quality'], 3), round(materialization['compression_fraction'] * 100, 2), ids, flush=True)

    output = Path('results/llm_scope')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'promoted.json').write_text(json.dumps(results, indent=2, sort_keys=True), encoding='utf-8')
    (output / 'promotion_failures.json').write_text(json.dumps(failures, indent=2, sort_keys=True), encoding='utf-8')
    store.close()
    from examples.refresh_catalog import refresh
    refresh(a.database, output / 'index.html')
    print('saved', output / 'promoted.json', flush=True)


if __name__ == '__main__':
    main()
