"""Create and optionally run a complete user-facing NeuralSieve demo.

The default walkthrough creates a user-owned evaluator and configuration, then
prints the command that runs the real physical search. ``--run`` launches it.
Use ``--family`` to print the equivalent entry point for another example model.
"""

import argparse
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
device: cuda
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
    "resnet_imagenet": "python -m neuralsieve.prune --config examples/classification/config_dog_prune_staged.yaml --visual",
    "dav2": "python -m examples.depth_real.run_v11 --config examples/depth_real/config.yaml --contract balanced_contract --limit 1 --budget 0 --max-components 3",
    "distilbert": "python -m examples.text_sentiment.run_pruning --model distilbert-base-uncased-finetuned-sst-2-english --limit 25 --max-layers 1",
}


def create_demo_files(root):
    generated = root / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    (generated / "__init__.py").write_text("", encoding="utf-8")
    (generated / "evaluator.py").write_text(EVALUATOR_SOURCE, encoding="utf-8")
    config = root / "generated_config.yaml"
    config.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    return config, generated / "evaluator.py"


def clear_demo_outputs(root):
    """Clear only files owned by this walkthrough's default demo run."""
    for path in (root, Path("results/demo_walkthrough")):
        if path.exists():
            shutil.rmtree(path)
    database = Path("results/demo_walkthrough.sqlite3")
    if database.exists():
        database.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["all", *sorted(FAMILY_COMMANDS)], default="smollm")
    parser.add_argument("--run", action="store_true", help="run the generated/current example")
    parser.add_argument("--clear", action="store_true",
                        help="clear only the walkthrough workspace and demo outputs before running")
    parser.add_argument("--root", default="demo/walkthrough", help="generated demo workspace")
    args = parser.parse_args()

    root = Path(args.root)
    if args.clear:
        clear_demo_outputs(root)
        print("Cleared demo workspace and results/demo_walkthrough outputs.")
    config, evaluator = create_demo_files(root)
    print("NeuralSieve complete walkthrough")
    print("1. Write the task evaluator:", evaluator)
    print("2. Write the experiment config:", config)
    print("3. Select the model-family backend and evaluator.")
    print("4. Run screening, promotion, physical materialization, beam search, and adaptive analysis.")
    print("5. Inspect the SQLite database, manifest, dependency graph, and keep list.")
    selected = FAMILY_COMMANDS if args.family == "all" else {args.family: FAMILY_COMMANDS[args.family]}
    print("\nAvailable model-family commands:")
    for family, command in selected.items():
        if family == "smollm":
            command = command.replace("demo/generated_config.yaml", str(config))
        print(f"  [{family}] {command}")
    if args.run:
        if args.family == "all":
            raise SystemExit("Choose one family when using --run")
        command = selected[args.family].replace("demo/generated_config.yaml", str(config))
        subprocess.run(command.split(), check=True)


if __name__ == "__main__":
    main()
