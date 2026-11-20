"""Promote sensitive fine-grained units within one conditional refinement region."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

from neuralsieve import ExperimentStore, add_physical_candidate

from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


def _candidate_hash(contract_id, sample_count, components):
    configuration = {
        "schema_version": "1.1.0",
        "contract_id": contract_id,
        "sample_count": sample_count,
        "modifications": [
            {
                "component_id": component,
                "modification_type": "physical_structural_reduction",
            }
            for component in sorted(components)
        ],
    }
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:20]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="refinement_results.json")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--database", default="results/databases/targeted_promotion.sqlite3")
    parser.add_argument("--output", default="results/targeted_promotion")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--depth", type=int, default=3, help="largest promoted combination")
    parser.add_argument("--combination-size", type=int,
                        help="test exactly this many promoted units")
    parser.add_argument("--base-components",
                        help="comma-separated override for the source base components")
    parser.add_argument("--min-drop", type=float, default=0.01,
                        help="minimum conditional quality drop identifying a sensitive unit")
    parser.add_argument("--max-candidates", type=int, default=200)
    args = parser.parse_args()

    source = json.loads(Path(args.source).read_text(encoding="utf-8"))
    base_components = list(source.get("base_components") or [])
    if args.base_components:
        base_components = [value.strip() for value in args.base_components.split(",") if value.strip()]
    baseline_quality = source["baseline_metrics"]["evaluator_quality"]
    sensitive = []
    for record in source.get("records", []):
        metrics = record.get("metrics") or {}
        component = (record.get("removed_components") or [])[-1:]
        if not component or not metrics.get("evaluator_quality"):
            continue
        drop = baseline_quality - metrics["evaluator_quality"]
        if drop >= args.min_drop:
            sensitive.append(component[0])
    sensitive = sorted(set(sensitive) - set(base_components))
    if not sensitive:
        raise SystemExit("No sensitive units found; lower --min-drop or inspect the source file")
    if args.depth < 1:
        raise SystemExit("--depth must be at least 2")
    if args.combination_size is not None and not 1 <= args.combination_size <= args.depth:
        raise SystemExit("--combination-size must be between 1 and --depth")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", local_files_only=local_only
    ).to(device).eval()
    materializer = QwenMaterializer()
    evaluator = ArithmeticScopeEvaluator()
    samples = EXPANDED_PROMPTS
    contract_id = "exact_arithmetic_v2"
    task_id = "llm_exact_arithmetic_v2"

    def generate(candidate):
        outputs = []
        for sample in samples:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": sample["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                generated = candidate.generate(
                    **encoded, max_new_tokens=args.max_new_tokens, do_sample=False
                )
            outputs.append(tokenizer.decode(
                generated[0][encoded["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip())
        return outputs

    original = model
    base_model, base_cost = materializer.materialize(original, base_components)
    references = generate(base_model)
    baseline_metrics = evaluator.evaluate(references, references, samples)
    before = sum(parameter.numel() for parameter in original.parameters())
    Path(args.database).parent.mkdir(parents=True, exist_ok=True)
    store = ExperimentStore(args.database)
    add_physical_candidate(
        store,
        {
            "removed_components": base_components,
            "parameter_count_before": before,
            "parameter_count_after": base_cost["parameter_count_after"],
            "parameter_equivalent_removed": base_cost["parameter_equivalent_removed"],
            "compression_fraction": base_cost["compression_fraction"],
            "metrics": baseline_metrics,
            "evaluator_quality_score": baseline_metrics["evaluator_quality"],
            "physical_materialization": base_cost,
        },
        task_identifier=task_id,
        contract_id=contract_id,
        sample_count=len(samples),
        evidence_status="directly_measured_promotion_baseline",
        provenance={"model": args.model, "device": str(device), "source": args.source,
                    "base_components": base_components, "sensitive_units": sensitive},
    )

    combinations = []
    sizes = [args.combination_size] if args.combination_size is not None else range(2, args.depth + 1)
    for size in sizes:
        combinations.extend(itertools.combinations(sensitive, size))
    combinations = combinations[:args.max_candidates]
    print("base_components", base_components, "sensitive_units", len(sensitive),
          "combinations", len(combinations), flush=True)

    results = []
    for index, combination in enumerate(combinations, 1):
        removed = base_components + list(combination)
        if store.has(_candidate_hash(contract_id, len(samples), removed)):
            continue
        try:
            altered, cost = materializer.materialize(original, removed)
            metrics = evaluator.evaluate(references, generate(altered), samples)
            item = {
                "removed_components": removed,
                "parameter_count_before": before,
                "parameter_count_after": cost["parameter_count_after"],
                "parameter_equivalent_removed": cost["parameter_equivalent_removed"],
                "compression_fraction": cost["compression_fraction"],
                "metrics": metrics,
                "evaluator_quality_score": metrics["evaluator_quality"],
                "conditional_degradation": baseline_metrics["evaluator_quality"] - metrics["evaluator_quality"],
                "physical_materialization": cost,
            }
            candidate_id = add_physical_candidate(
                store, item, task_identifier=task_id, contract_id=contract_id,
                sample_count=len(samples),
                evidence_status="directly_measured_refinement_interaction",
                provenance={"model": args.model, "device": str(device), "source": args.source,
                            "base_components": base_components, "combination_size": len(combination)},
            )
            results.append({"candidate_id": candidate_id, **item})
            print(index, "/", len(combinations), round(metrics["evaluator_quality"], 4),
                  round(cost["compression_fraction"] * 100, 3), combination, flush=True)
        except (RuntimeError, ValueError) as exc:
            results.append({"removed_components": removed, "error": f"{type(exc).__name__}: {exc}"})
            print(index, "/", len(combinations), "FAILED", combination, exc, flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "promotion_results.json").write_text(json.dumps({
        "model": args.model,
        "source": args.source,
        "base_components": base_components,
        "sensitive_units": sensitive,
        "baseline_metrics": baseline_metrics,
        "depth": args.depth,
        "records": results,
        "evidence_status": "directly_measured_refinement_interactions",
    }, indent=2, sort_keys=True), encoding="utf-8")
    store.close()
    print("saved", output / "promotion_results.json", flush=True)


if __name__ == "__main__":
    main()
