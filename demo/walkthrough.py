"""Create and optionally run a complete user-facing NeuralSieve demo.

The default walkthrough creates a user-owned evaluator and configuration, then
prints the command that runs the real physical search. ``--run`` launches it.
Use ``--family`` to print the equivalent entry point for another example model.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


EVALUATOR_SOURCE = '''"""User-written evaluator for the NeuralSieve demo."""
import re


class DemoArithmeticEvaluator:
    version = "demo_arithmetic_evaluator_v1"

    def _answer(self, text):
        numbers = re.findall(r"-?\\d+", (text or "").replace(",", ""))
        return int(numbers[-1]) if numbers else None

    def evaluate(self, references, candidates, samples):
        in_scope = [sample for sample in samples if sample["scope"] == "in_scope"]
        correct = sum(
            self._answer(output) == sample["answer"]
            for sample, output in zip(samples, candidates)
            if sample["scope"] == "in_scope"
        )
        quality = correct / max(len(in_scope), 1)
        return {
            "evaluator_version": self.version,
            "sample_count": len(samples),
            "in_scope_count": len(in_scope),
            "arithmetic_exact_accuracy": quality,
            "evaluator_quality": quality,
        }
'''


CONFIG_TEMPLATE = '''runner: neuralsieve.prune:run_from_config
factory: examples.llm_scope.prune_adapter:build
evaluator: demo.generated.evaluator:DemoArithmeticEvaluator

model: HuggingFaceTB/SmolLM2-360M-Instruct
device: auto
offline: true
max_new_tokens: 16

task_identifier: demo_user_defined_task
contract_id: demo_user_defined_contract
database: results/demo_walkthrough.sqlite3
output: results/demo_walkthrough

search:
  granularity: 10
  screen_samples: all
  screen_strategy: exhaustive
  promotion_strategy: high_recall
  keep_top_per_region: 3
  uncertainty_margin: 0.1
  random_controls_per_region: 2
  atomic_budget: 0
  promote: 32
  promotion_depth: 4
  beam_width: 4
  branch_factor: 8
  minimum_quality: 0.65

adaptive_refinement:
  enabled: true
  metric: evaluator_quality
  beam_width: 4
  max_depth: 4
  top_paths: 10
  refinement_threshold: 0.6
  top_refinements: 5
'''


FAMILY_COMMANDS = {
    "smollm": "python -m neuralsieve.prune --config demo/generated_config.yaml --visual",
    "resnet_imagenet": "python -m neuralsieve.prune --config demo/config_resnet_prune.yaml --visual",
    "dav2": "python -m neuralsieve.prune --config demo/config_dav2_prune.yaml --visual",
    "distilbert": "python -m neuralsieve.prune --config demo/config_distilbert_prune.yaml --visual",
}

FAMILY_EVALUATORS = {
    "smollm": "generated evaluator created by this walkthrough",
    "resnet_imagenet": "examples/classification/dog_evaluator.py",
    "dav2": "examples/depth_real/prune_adapter.py",
    "distilbert": "examples/text_sentiment/evaluator.py",
}

FAMILY_CONFIGS = {
    "resnet_imagenet": "demo/config_resnet_prune.yaml",
    "dav2": "demo/config_dav2_prune.yaml",
    "distilbert": "demo/config_distilbert_prune.yaml",
}


def create_demo_files(root):
    root.mkdir(parents=True, exist_ok=True)
    # Keep the generated evaluator on a stable importable package path. The
    # generated config is intentionally allowed to live under a custom root.
    generated = Path("demo/generated")
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "__init__.py").write_text("", encoding="utf-8")
    (generated / "evaluator.py").write_text(EVALUATOR_SOURCE, encoding="utf-8")
    config = root / "generated_config.yaml"
    config.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    return config, generated / "evaluator.py"


def clear_demo_outputs(root):
    """Clear only files owned by this walkthrough's default demo run."""
    for path in (
        root,
        Path("demo/generated"),
        Path("results/demo_walkthrough"),
        Path("results/demo_walkthrough.sqlite3"),
        Path("results/demo_resnet_prune"),
        Path("results/demo_resnet_prune.sqlite3"),
        Path("results/demo_dav2_prune_v2"),
        Path("results/demo_dav2_prune_v2.sqlite3"),
        Path("results/demo_distilbert_prune"),
        Path("results/demo_distilbert_prune.sqlite3"),
    ):
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()


def _missing_prerequisites(family):
    if family == "resnet_imagenet":
        import importlib.util
        import yaml
        if importlib.util.find_spec("torchvision") is None:
            return ["Python package torchvision is not installed"]
        config = yaml.safe_load(Path(FAMILY_CONFIGS[family]).read_text(encoding="utf-8"))
        missing = []
        for label, key in (("ResNet checkpoint", "checkpoint"),
                           ("ImageNet dataset", "dataset_root")):
            path = Path(config[key])
            if not path.exists():
                missing.append(f"{label}: {path}")
        return missing
    if family == "distilbert":
        import importlib.util
        missing = [package for package in ("datasets", "transformers")
                   if importlib.util.find_spec(package) is None]
        return [f"Python package {package} is not installed" for package in missing]
    if family != "dav2":
        return []
    import importlib.util
    if importlib.util.find_spec("cv2") is None:
        return ["Python package opencv-python-headless is not installed (provides cv2)"]
    import yaml
    config = yaml.safe_load(Path(FAMILY_CONFIGS[family]).read_text(encoding="utf-8"))
    missing = []
    try:
        import torch
        if config.get("teacher", {}).get("device") == "cuda" and not torch.cuda.is_available():
            missing.append("CUDA is required by the DAV2 demo but torch.cuda.is_available() is false")
    except ImportError:
        missing.append("Python package torch is not installed")
    project = Path(config["external_projects"]["dav2"]["path"])
    checkpoint = Path(config["teacher"]["checkpoint"])
    dataset = Path(config["dataset"]["path"])
    for label, path in (("DAV2 external project", project),
                        ("DAV2 checkpoint", checkpoint),
                        ("DAV2 dataset", dataset)):
        if not path.exists():
            missing.append(f"{label}: {path}")
    return missing


def _step(number, title, body, pause=True):
    print("\n" + "═" * 72)
    print(f"STEP {number} · {title}")
    print("─" * 72)
    print(body)
    if pause:
        input("\nPress Enter to continue...")


def _preview(path, lines=18):
    content = Path(path).read_text(encoding="utf-8").splitlines()
    print("\n".join(f"  {line}" for line in content[:lines]))
    if len(content) > lines:
        print(f"  ... ({len(content) - lines} more lines)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["all", *sorted(FAMILY_COMMANDS)], default="smollm")
    parser.add_argument("--faimly", dest="family", choices=["all", *sorted(FAMILY_COMMANDS)], help=argparse.SUPPRESS)
    parser.add_argument("--run", action="store_true", help="run the generated/current example")
    parser.add_argument("--clear", action="store_true",
                        help="clear only the walkthrough workspace and demo outputs before running")
    parser.add_argument("--no-pause", action="store_true",
                        help="do not wait for Enter between tutorial phases")
    parser.add_argument("--root", default="demo/walkthrough", help="generated demo workspace")
    args = parser.parse_args()

    root = Path(args.root)
    if args.clear:
        clear_demo_outputs(root)
        print("Cleared demo workspace and results/demo_walkthrough outputs.")
    if args.family in ("smollm", "all"):
        config, evaluator = create_demo_files(root)
        if args.family == "all":
            config = None
            evaluator = None
    else:
        config = Path(FAMILY_CONFIGS[args.family]) if args.family != "all" else None
        evaluator = Path(FAMILY_EVALUATORS[args.family]) if args.family != "all" else None
    print("\n" + "═" * 72)
    print("NEURALSIEVE · INTERACTIVE TECH DEMO")
    print("═" * 72)
    print("This walkthrough creates the evaluator, creates the config, launches")
    print("physical pruning, and explains the evidence produced by the search.")
    if args.family == "all":
        print("\nModel-family evaluator implementations:")
        for family, path in FAMILY_EVALUATORS.items():
            print(f"  [{family}] {path}")
        if not args.no_pause:
            input("\nPress Enter to continue...")
    else:
        _step(1, "Inspect the user-owned evaluator",
              "The evaluator defines what NeuralSieve is allowed to preserve.\n"
              "NeuralSieve does not invent the task objective.\n\n"
              f"Evaluator used by this example: {evaluator}\n\nSource preview:",
              False)
        if evaluator.exists():
            _preview(evaluator, lines=24)
        else:
            print("  Evaluator source is supplied by the external model project.")
        if not args.no_pause:
            input("\nPress Enter to continue...")
    _step(2, "Load the experiment config",
          "The config connects the model, backend, evaluator, search budget,\n"
          "granularity, database, and adaptive analysis.\n\n"
          f"Config used by this example: {config}\n\nConfig preview:",
          False)
    if config is not None and config.exists():
        _preview(config)
    else:
        print("  The all-families view lists each config without opening one.")
    if not args.no_pause:
        input("\nPress Enter to continue...")
    selected = dict(FAMILY_COMMANDS) if args.family == "all" else {args.family: FAMILY_COMMANDS[args.family]}
    generated_config = root / "generated_config.yaml"
    if "smollm" in selected and generated_config.exists():
        selected["smollm"] = f"python -m neuralsieve.prune --config {generated_config} --visual"
    print("\nAvailable model-family commands:")
    for family, command in selected.items():
        print(f"  [{family}] {command}")
    if args.family != "all":
        print("\nThis model-family command includes --visual for the live NeuralSieve TUI.")
    if args.run:
        if args.family == "all":
            raise SystemExit("Choose one family when using --run")
        command = selected[args.family]
        missing = _missing_prerequisites(args.family)
        if missing:
            setup_hint = "\n\nFor the self-contained DAV2 showcase, run:\n  python -m demo.setup_dav2" if args.family == "dav2" else ""
            _step(3, "Environment check", "This example cannot run yet because:\n\n" +
                  "\n".join(f"  - {item}" for item in missing) +
                  setup_hint +
                  "\n\nUpdate the paths in the example config or install the external assets, then rerun the same walkthrough.",
                  not args.no_pause)
            return
        _step(3, "Run the real pruning process",
              "This command performs screening, promotion, physical materialization,\n"
              "beam search, caching, and adaptive dependency analysis:\n\n" + command,
              not args.no_pause)
        try:
            subprocess.run(command.split(), check=True)
        except subprocess.CalledProcessError as exc:
            print(f"\nThe example command exited with status {exc.returncode}.")
            print("The walkthrough preserved all output produced before the failure.")
            return

        import yaml
        run_config = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        run_output = Path(run_config.get("output", "results/neuralsieve_prune"))
        manifest_path = run_output / "prune_manifest.json"
        summary_path = run_output / "dependency_analysis" / "adaptive_summary.json"
        report = "The physical run completed."
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            baseline = (manifest.get("baseline_full") or {}).get("evaluator_quality")
            beam = manifest.get("final_beam") or []
            report += f"\nBaseline quality: {baseline}"
            if beam:
                best = max(beam, key=lambda item: (item.get("compression_fraction", 0), item.get("quality", 0)))
                report += f"\nBest measured compression: {best.get('compression_fraction', 0) * 100:.2f}%"
                report += f"\nBest measured quality: {best.get('quality')}"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            report += f"\nDependency graph: {summary.get('nodes')} nodes, {summary.get('edges')} edges"
            report += f"\nCandidate paths: {summary.get('paths')}"
            report += f"\nRefinement decisions: {summary.get('refinement_decisions')}"
        _step(4, "Inspect the evidence", report +
              "\n\nEvery candidate remains in SQLite. The manifest records provenance.\n"
              "The dependency directory contains paths, refinement decisions,\n"
              "and conservative protected-component candidates.", not args.no_pause)
        print("\nDemo artifacts: results/demo_walkthrough/")


if __name__ == "__main__":
    main()
