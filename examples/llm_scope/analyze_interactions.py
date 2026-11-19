"""Analyze Qwen single/pair ablations without running model inference."""
import argparse
import csv
import json
from pathlib import Path

from neuralsieve import ExperimentStore


def _candidate_rows(database):
    store = ExperimentStore(database)
    rows = []
    for row in store.all():
        item = (row.get('metadata') or {}).get('v11_candidate') or {}
        components = tuple(sorted(item.get('removed_components') or []))
        if not item or not components:
            continue
        metrics = item.get('metrics') or row.get('metrics') or {}
        rows.append({
            'candidate_id': row['configuration_hash'],
            'components': components,
            'component_count': len(components),
            'quality': item.get('evaluator_quality_score', metrics.get('evaluator_quality')),
            'compression_fraction': item.get('compression_fraction', 0.0),
            'metrics': metrics,
        })
    store.close()
    return rows


def compute_interactions(database, metric='evaluator_quality'):
    rows = _candidate_rows(database)
    by_components = {row['components']: row for row in rows}
    singles = {components[0]: row for components, row in by_components.items() if len(components) == 1 and row['quality'] is not None}
    baseline_quality = None
    store = ExperimentStore(database)
    for row in store.all():
        item = (row.get('metadata') or {}).get('v11_candidate') or {}
        if not (item.get('removed_components') or []):
            metrics = item.get('metrics') or row.get('metrics') or {}
            baseline_quality = metrics.get(metric, item.get('evaluator_quality_score'))
            break
    store.close()
    if baseline_quality is None:
        raise RuntimeError('baseline quality is unavailable')

    interactions = []
    for components, pair in by_components.items():
        if len(components) != 2 or pair['quality'] is None:
            continue
        left, right = components
        if left not in singles or right not in singles:
            continue
        left_quality = singles[left]['quality']
        right_quality = singles[right]['quality']
        d_left = baseline_quality - left_quality
        d_right = baseline_quality - right_quality
        d_pair = baseline_quality - pair['quality']
        interactions.append({
            'candidate_id': pair['candidate_id'],
            'component_a': left,
            'component_b': right,
            'baseline_quality': baseline_quality,
            'single_a_quality': left_quality,
            'single_b_quality': right_quality,
            'pair_quality': pair['quality'],
            'single_a_degradation': d_left,
            'single_b_degradation': d_right,
            'pair_degradation': d_pair,
            'expected_additive_degradation': d_left + d_right,
            'interaction_residual': d_pair - d_left - d_right,
            'compression_fraction': pair['compression_fraction'],
            'evidence_status': 'derived_interaction_from_measured_structural_ablations',
        })
    return interactions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--database', default='results/databases/llm_scope_v2.sqlite3')
    parser.add_argument('--output', default='results/llm_scope_v2_interactions')
    parser.add_argument('--metric', default='evaluator_quality')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    interactions = compute_interactions(args.database, args.metric)
    interactions.sort(key=lambda row: row['interaction_residual'], reverse=True)
    (output / 'interaction_pairs.json').write_text(json.dumps(interactions, indent=2, sort_keys=True), encoding='utf-8')
    fields = list(interactions[0]) if interactions else ['candidate_id', 'component_a', 'component_b', 'interaction_residual', 'evidence_status']
    with (output / 'interaction_pairs.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(interactions)
    summary = {
        'database': args.database,
        'metric': args.metric,
        'pair_count': len(interactions),
        'strongest_positive_interactions': interactions[:10],
        'strongest_negative_interactions': sorted(interactions, key=lambda row: row['interaction_residual'])[:10],
        'evidence_status': 'derived_interaction_from_measured_structural_ablations',
    }
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    print('pairs', len(interactions), 'output', output, flush=True)


if __name__ == '__main__':
    main()
