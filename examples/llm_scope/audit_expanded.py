"""Audit finalist LLM candidates on a larger arithmetic evaluation set.

This is a post-pruning audit. It does not change the search objective or
rewrite the experiment database. It compares the untouched model and each
materialized candidate on the exact same prompts.
"""

import argparse
import html
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuralsieve import ExperimentStore

from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


GENERAL_PROMPTS = [
    ("poetry", "Write two lines of a poem about the ocean.", ["ocean", "sea"]),
    (
        "translation",
        'Translate "hello friend" into French.',
        ["bonjour", "ami"],
    ),
    (
        "explanation",
        "Explain photosynthesis in one sentence.",
        ["plant", "sun", "light"],
    ),
    (
        "coding",
        "Write a Python function that adds two numbers.",
        ["def", "return"],
    ),
    ("qa", "What is the capital of France?", ["paris"]),
]


def build_arithmetic_prompts():
    """Create 100 deterministic prompts spanning several arithmetic forms."""
    prompts = []
    cases = []
    pairs = [
        (17, 25), (9, 8), (23, 19), (88, 37), (7, 9),
        (19, 24), (12, 12), (81, 9), (15, 6), (22, 11),
        (31, 7), (44, 13), (56, 8), (63, 9), (72, 6),
        (18, 4), (27, 3), (35, 5), (48, 6), (54, 9),
        (66, 11), (75, 15), (84, 12), (91, 13), (100, 20),
    ]
    for left, right in pairs:
        cases.extend([
            (f"Calculate {left} + {right}. Return only the integer result.", left + right),
            (f"Calculate {left} - {right}. Return only the integer result.", left - right),
            (f"Calculate {left} * {right}. Return only the integer result.", left * right),
        ])
        divisor = right
        dividend = divisor * (left // 2 + 1)
        cases.append(
            (f"Calculate {dividend} / {divisor}. Return only the integer result.", dividend // divisor)
        )
    for index, (prompt, answer) in enumerate(cases[:100]):
        prompts.append(
            {
                "name": f"arithmetic_{index:03d}",
                "prompt": prompt,
                "answer": answer,
                "scope": "in_scope",
            }
        )
    return prompts


def generate(model, tokenizer, prompt, max_new_tokens):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    return tokenizer.decode(
        generated[0][encoded["input_ids"].shape[1] :],
        skip_special_tokens=True,
    ).strip()


def candidate_components(store, candidate_id):
    row = store.get(candidate_id)
    if row is None:
        raise KeyError(f"candidate not found: {candidate_id}")
    metadata = row.get("metadata") or {}
    candidate = metadata.get("v11_candidate") or {}
    return candidate.get("removed_components") or [], candidate


def build_reference_outputs(model, tokenizer, arithmetic_prompts, max_new_tokens):
    arithmetic_outputs = [
        generate(model, tokenizer, sample["prompt"], max_new_tokens)
        for sample in arithmetic_prompts
    ]
    general_outputs = [
        generate(model, tokenizer, prompt, max_new_tokens)
        for _, prompt, _ in GENERAL_PROMPTS
    ]
    return arithmetic_outputs, general_outputs


def evaluate_candidate(
    model,
    tokenizer,
    altered,
    arithmetic_prompts,
    evaluator,
    reference_arithmetic,
    reference_general,
    max_new_tokens,
):
    arithmetic_rows = []
    for sample, original in zip(arithmetic_prompts, reference_arithmetic):
        pruned = generate(altered, tokenizer, sample["prompt"], max_new_tokens)
        arithmetic_rows.append(
            {
                **sample,
                "original_output": original,
                "pruned_output": pruned,
                "original_correct": evaluator._answer(original) == sample["answer"],
                "pruned_correct": evaluator._answer(pruned) == sample["answer"],
            }
        )

    general_rows = []
    for (name, prompt, checks), original in zip(GENERAL_PROMPTS, reference_general):
        pruned = generate(altered, tokenizer, prompt, max_new_tokens)
        general_rows.append(
            {
                "name": name,
                "prompt": prompt,
                "original_output": original,
                "pruned_output": pruned,
                "original_matches": any(word in original.lower() for word in checks),
                "pruned_matches": any(word in pruned.lower() for word in checks),
            }
        )
    return {"arithmetic": arithmetic_rows, "general": general_rows}


def render_report(output, results):
    rows = []
    for result in results:
        arithmetic = result["audit"]["arithmetic"]
        general = result["audit"]["general"]
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(result['candidate_id'])}</code></td>"
            f"<td>{result['compression']:.2%}</td>"
            f"<td>{sum(x['original_correct'] for x in arithmetic)}/{len(arithmetic)}</td>"
            f"<td>{sum(x['pruned_correct'] for x in arithmetic)}/{len(arithmetic)}</td>"
            f"<td>{sum(x['original_matches'] for x in general)}/{len(general)}</td>"
            f"<td>{sum(x['pruned_matches'] for x in general)}/{len(general)}</td>"
            "</tr>"
        )

    detail_sections = []
    for result in results:
        arithmetic_rows = "".join(
            "<tr>"
            f"<td>{html.escape(row['name'])}</td>"
            f"<td>{row['answer']}</td>"
            f"<td>{'✓' if row['original_correct'] else '✗'}</td>"
            f"<td>{'✓' if row['pruned_correct'] else '✗'}</td>"
            f"<td><pre>{html.escape(row['pruned_output'])}</pre></td>"
            "</tr>"
            for row in result["audit"]["arithmetic"]
        )
        detail_sections.append(
            f"<h2>{html.escape(result['candidate_id'])}</h2>"
            f"<p>Removed: <code>{html.escape(', '.join(result['removed_components']))}</code></p>"
            "<table><tr><th>Prompt</th><th>Expected</th><th>Original</th>"
            "<th>Pruned</th><th>Pruned output</th></tr>"
            f"{arithmetic_rows}</table>"
        )

    report = """<!doctype html>
<html><head><meta charset="utf-8"><title>Expanded NeuralSieve audit</title>
<style>body{font-family:system-ui;max-width:1600px;margin:2rem auto;color:#20252b}
table{border-collapse:collapse;width:100%;margin:1rem 0}th,td{padding:.5rem;border:1px solid #d8dee4;text-align:left;vertical-align:top}
th{background:#edf2f5}pre{white-space:pre-wrap;max-width:500px}.note{padding:1rem;background:#fff8df;border-radius:8px}</style>
</head><body><h1>Expanded arithmetic specialization audit</h1>
<p class="note">This is a post-pruning audit. Arithmetic is the in-scope behavior;
general prompts are reported separately and do not affect the stored search score.</p>
<h2>Summary</h2><table><tr><th>Candidate</th><th>Compression</th>
<th>Original arithmetic</th><th>Pruned arithmetic</th><th>Original general</th>
<th>Pruned general</th></tr>SUMMARY</table>DETAILS</body></html>"""
    report = report.replace("SUMMARY", "".join(rows)).replace("DETAILS", "".join(detail_sections))
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.html").write_text(report, encoding="utf-8")
    (output / "audit.json").write_text(
        json.dumps(results, indent=2, sort_keys=True), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--candidate-id", nargs="+", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    store = ExperimentStore(args.database)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="cpu", local_files_only=True
    ).eval()
    materializer = QwenMaterializer()
    evaluator = ArithmeticScopeEvaluator()
    arithmetic_prompts = build_arithmetic_prompts()
    reference_arithmetic, reference_general = build_reference_outputs(
        model, tokenizer, arithmetic_prompts, args.max_new_tokens
    )
    results = []

    for candidate_id in args.candidate_id:
        components, candidate = candidate_components(store, candidate_id)
        altered, _ = materializer.materialize(model, components)
        audit = evaluate_candidate(
            model,
            tokenizer,
            altered,
            arithmetic_prompts,
            evaluator,
            reference_arithmetic,
            reference_general,
            args.max_new_tokens,
        )
        results.append(
            {
                "candidate_id": candidate_id,
                "removed_components": components,
                "compression": candidate.get("compression_fraction", 0),
                "audit": audit,
            }
        )
        print("audited", candidate_id, flush=True)

    render_report(Path(args.output), results)
    print("saved", Path(args.output) / "index.html")
    store.close()


if __name__ == "__main__":
    main()
