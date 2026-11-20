"""Validate a focused refinement branch on a larger deterministic prompt set."""

import argparse
import json
import os
from pathlib import Path

from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


def validation_prompts(count, offset=0):
    """Create reproducible integer arithmetic prompts, balanced by operation."""
    operations = []
    for index in range(offset, offset + count):
        a = 17 + index * 13
        b = 3 + index * 7
        operations.append((f"Calculate {a} + {b}. Return only the integer result.", a + b))
        operations.append((f"Calculate {a + b} - {a}. Return only the integer result.", b))
        operations.append((f"Calculate {b} * {index % 9 + 2}. Return only the integer result.", b * (index % 9 + 2)))
        divisor = index % 9 + 2
        operations.append((f"Calculate {(index + 4) * divisor} / {divisor}. Return only the integer result.", index + 4))
    return [{"scope": "in_scope", "prompt": prompt, "answer": answer} for prompt, answer in operations]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="promotion_results.json")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--output", default="results/refinement_validation/validation.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prompt-groups", type=int, default=25,
                        help="groups of four prompts; 25 gives 100 total")
    parser.add_argument("--offset", type=int, default=0,
                        help="start at a different arithmetic prompt index for an independent split")
    parser.add_argument("--extra-components", default="",
                        help="additional components to test on top of the conditional base")
    parser.add_argument("--only-extra", action="store_true",
                        help="skip source candidates and evaluate only the extra combination")
    args = parser.parse_args()

    source = json.loads(Path(args.source).read_text(encoding="utf-8"))
    base_components = list(source.get("base_components") or [])
    extra_components = [
        value.strip() for value in args.extra_components.split(",") if value.strip()
    ]
    candidates = [record for record in source.get("records", []) if not record.get("error")]
    samples = validation_prompts(args.prompt_groups, args.offset)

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

    evaluations = []
    states = [("untouched", [])]
    states.append(("conditional_base", base_components))
    if extra_components:
        states.append(("base_plus_extra", base_components + extra_components))
    if not args.only_extra:
        for index, record in enumerate(candidates):
            states.append((f"candidate_{index:03d}", record["removed_components"]))

    for label, removed in states:
        candidate, cost = materializer.materialize(model, removed)
        metrics = evaluator.evaluate([], generate(candidate), samples)
        evaluations.append({
            "label": label,
            "removed_components": removed,
            "metrics": metrics,
            "parameter_count_after": cost["parameter_count_after"],
            "compression_fraction": cost["compression_fraction"],
        })
        print(label, round(metrics["evaluator_quality"], 4),
              round(cost["compression_fraction"] * 100, 3), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "model": args.model,
        "source": args.source,
        "prompt_count": len(samples),
        "prompt_offset": args.offset,
        "base_components": base_components,
        "evaluations": evaluations,
        "evidence_status": "directly_measured_large_split_validation",
    }, indent=2, sort_keys=True), encoding="utf-8")
    print("saved", output, flush=True)


if __name__ == "__main__":
    main()
