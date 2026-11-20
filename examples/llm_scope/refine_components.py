"""Run targeted physical refinement for components selected by dependency analysis.

This is intentionally a small extension of the existing Qwen experiment.  It
does not replace the broad search: it consumes its refinement recommendation,
tests the children of the selected layer, and stores the measurements in a
separate standard NeuralSieve candidate database.
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from neuralsieve import ExperimentStore, add_physical_candidate

from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


def _decision_layers(path):
    """Return layer indices from dependency refinement decisions."""
    decisions = json.loads(Path(path).read_text(encoding="utf-8"))
    layers = []
    for decision in decisions:
        match = re.search(r"layers\[(\d+)\]", decision.get("node_id", ""))
        if match and int(match.group(1)) not in layers:
            layers.append(int(match.group(1)))
    return layers


def _children(
    materializer,
    model,
    layers,
    include_attention=True,
    include_mlp=True,
    mlp_unit_size=256,
    mlp_groups=None,
    mlp_unit_range=None,
):
    """Discover the physically removable children of selected layers."""
    components = []
    selected_mlp_groups = None if mlp_groups is None else set(mlp_groups)

    discovered = materializer.discover_components(model)
    if mlp_unit_size != 256 and include_mlp:
        discovered = [
            component for component in discovered
            if ".mlp.group[" not in component
        ]
        discovered.extend(
            materializer.discover_fine_mlp_components(
                model, layers=layers, unit_size=mlp_unit_size
            )
        )

    for component in discovered:
        match = re.search(r"layers\[(\d+)\]", component)
        if not match or int(match.group(1)) not in layers:
            continue
        is_attention = ".self_attn.group[" in component
        is_mlp = ".mlp.group[" in component or ".mlp.unit" in component
        if is_mlp and selected_mlp_groups is not None:
            group_match = re.search(r"\.mlp\.group\[(\d+)\]", component)
            unit_match = re.search(r"\.mlp\.unit(\d+)\[(\d+)\]", component)
            group_index = int(group_match.group(1)) if group_match else None
            if unit_match:
                unit_size = int(unit_match.group(1))
                unit_index = int(unit_match.group(2))
                group_index = (unit_size * unit_index) // 256
            if group_index not in selected_mlp_groups:
                continue
        if is_mlp and mlp_unit_range is not None and ".mlp.unit" in component:
            unit_match = re.search(r"\.mlp\.unit\d+\[(\d+)\]", component)
            if unit_match and int(unit_match.group(1)) not in mlp_unit_range:
                continue
        if (is_attention and include_attention) or (is_mlp and include_mlp):
            components.append(component)
    return components


def _candidate_hash(contract_id, sample_count, components):
    components = sorted(components)
    configuration = {
        "schema_version": "1.1.0",
        "contract_id": contract_id,
        "sample_count": sample_count,
        "modifications": [{
            "component_id": component,
            "modification_type": "physical_structural_reduction",
        } for component in components],
    }
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:20]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--decisions", required=True, help="dependency/refinement_decisions.json")
    parser.add_argument("--layers", help="comma-separated override, e.g. 6,4")
    parser.add_argument(
        "--base-components",
        default="",
        help="comma-separated components to remove before probing each child",
    )
    parser.add_argument("--database", default="results/databases/targeted_refinement.sqlite3")
    parser.add_argument("--output", default="results/targeted_refinement")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prompt-set", choices=("expanded",), default="expanded")
    parser.add_argument("--no-attention", action="store_true")
    parser.add_argument("--no-mlp", action="store_true")
    parser.add_argument(
        "--unit-size",
        type=int,
        default=256,
        help="MLP intermediate-neuron unit size; 256 keeps historical groups",
    )
    parser.add_argument(
        "--mlp-groups",
        help="optional parent MLP groups to refine, e.g. 0,1,3,5",
    )
    parser.add_argument(
        "--mlp-unit-range",
        help="inclusive-exclusive unit index range, e.g. 1760:1792",
    )
    args = parser.parse_args()

    if args.layers:
        layers = [int(value) for value in args.layers.split(",") if value.strip()]
    else:
        layers = _decision_layers(args.decisions)
    if not layers:
        raise SystemExit("No layer decisions found; pass --layers explicitly")
    if args.unit_size <= 0:
        raise SystemExit("--unit-size must be positive")
    selected_mlp_groups = None
    if args.mlp_groups:
        selected_mlp_groups = [
            int(value) for value in args.mlp_groups.split(",") if value.strip()
        ]
    selected_mlp_unit_range = None
    if args.mlp_unit_range:
        try:
            start, end = (int(value) for value in args.mlp_unit_range.split(":", 1))
        except ValueError as exc:
            raise SystemExit("--mlp-unit-range must look like START:END") from exc
        if end <= start:
            raise SystemExit("--mlp-unit-range END must be greater than START")
        selected_mlp_unit_range = set(range(start, end))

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

    base_components = [value.strip() for value in args.base_components.split(",") if value.strip()]
    base_model, base_materialization = materializer.materialize(model, base_components) if base_components else (model, {
        "parameter_count_after": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_equivalent_removed": 0,
        "compression_fraction": 0.0,
    })
    references = generate(base_model)
    baseline_metrics = evaluator.evaluate(references, references, samples)
    before = sum(parameter.numel() for parameter in model.parameters())
    Path(args.database).parent.mkdir(parents=True, exist_ok=True)
    store = ExperimentStore(args.database)
    add_physical_candidate(
        store,
        {
            "removed_components": base_components,
            "parameter_count_before": before,
            "parameter_count_after": base_materialization["parameter_count_after"],
            "parameter_equivalent_removed": base_materialization["parameter_equivalent_removed"],
            "compression_fraction": base_materialization["compression_fraction"],
            "metrics": baseline_metrics,
            "evaluator_quality_score": baseline_metrics["evaluator_quality"],
            "physical_materialization": {
                "physical_pruning_status": "untouched_baseline",
                "materializer": "QwenMaterializer",
            },
        },
        task_identifier=task_id,
        contract_id=contract_id,
        sample_count=len(samples),
        evidence_status="directly_measured_conditional_baseline" if base_components else "directly_measured_refinement_baseline",
        provenance={
            "model": args.model,
            "device": str(device),
            "evaluator_version": evaluator.version,
            "refinement_layers": layers,
            "refinement_source": str(args.decisions),
            "base_components": base_components,
        },
    )

    components = _children(
        materializer,
        model,
        layers,
        include_attention=not args.no_attention,
        include_mlp=not args.no_mlp,
        mlp_unit_size=args.unit_size,
        mlp_groups=selected_mlp_groups,
        mlp_unit_range=selected_mlp_unit_range,
    )
    output_records = []
    pending = [
        component for component in components
        if not store.has(_candidate_hash(contract_id, len(samples), base_components + [component]))
    ]
    print("refinement_layers", layers, "children", len(components), "pending", len(pending), flush=True)
    for index, component in enumerate(pending, 1):
        try:
            removed_components = base_components + [component]
            altered, materialization = materializer.materialize(model, removed_components)
            metrics = evaluator.evaluate(references, generate(altered), samples)
            layer_match = re.search(r"layers\[(\d+)\]", component)
            parent_component = f"model.layers[{layer_match.group(1)}]" if layer_match else None
            item = {
                "removed_components": removed_components,
                "parameter_count_before": before,
                "parameter_count_after": materialization["parameter_count_after"],
                "parameter_equivalent_removed": materialization["parameter_equivalent_removed"],
                "compression_fraction": materialization["compression_fraction"],
                "metrics": metrics,
                "evaluator_quality_score": metrics["evaluator_quality"],
                "base_state_metrics": baseline_metrics,
                "conditional_degradation": baseline_metrics["evaluator_quality"] - metrics["evaluator_quality"],
                "physical_materialization": materialization,
            }
            candidate_id = add_physical_candidate(
                store,
                item,
                task_identifier=task_id,
                contract_id=contract_id,
                sample_count=len(samples),
                evidence_status="directly_measured_refinement_child",
                provenance={
                    "model": args.model,
                    "device": str(device),
                    "evaluator_version": evaluator.version,
                    "refinement_layers": layers,
                    "refinement_source": str(args.decisions),
                    "parent_component": parent_component,
                    "base_components": base_components,
                    "evidence_status_detail": "directly_measured_conditional_child" if base_components else "directly_measured_refinement_child",
                },
            )
            output_records.append({"candidate_id": candidate_id, **item})
            print(index, "/", len(pending), round(metrics["evaluator_quality"], 4),
                  round(materialization["compression_fraction"] * 100, 3), component, flush=True)
        except (RuntimeError, ValueError) as exc:
            output_records.append({
                "removed_components": base_components + [component],
                "error": f"{type(exc).__name__}: {exc}",
                "evidence_status": "materialization_failed",
            })
            print(index, "/", len(pending), "FAILED", component, exc, flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "refinement_results.json").write_text(json.dumps({
        "model": args.model,
        "layers": layers,
        "base_components": base_components,
        "unit_size": args.unit_size,
        "mlp_groups": selected_mlp_groups,
        "components": components,
        "baseline_metrics": baseline_metrics,
        "records": output_records,
        "evidence_status": "directly_measured_refinement_children",
    }, indent=2, sort_keys=True), encoding="utf-8")
    store.close()
    print("saved", output / "refinement_results.json", flush=True)


if __name__ == "__main__":
    main()
