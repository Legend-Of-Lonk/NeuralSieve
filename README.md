# NeuralSieve

NeuralSieve is an evaluator-driven framework for discovering how much of a
pretrained model is required for a specific task, then physically materializing
smaller versions of that model.

Its central question is:

> What task-relevant behavior survives as model structure is removed, and where
> is the capacity cliff?

NeuralSieve does not assume that a model should preserve all of its original
capabilities. The researcher supplies the task, data, evaluator, and acceptable
behavior. The evaluator is authoritative.

## What it does

The current workflow supports:

- whole-layer and whole-block removal;
- attention-group and MLP-group reductions;
- channel and neuron-group reductions where a backend supports them;
- mixed-granularity beam search;
- conditional dependency analysis;
- adaptive refinement of task-sensitive regions;
- physical model materialization rather than runtime masking;
- SQLite persistence of every measured candidate;
- resumable searches with deterministic candidate identities;
- a live terminal interface with `--visual`.

The framework keeps analysis and materialization separate. A component can be
identified as task-sensitive even when the current model family cannot safely
convert that component into a smaller executable checkpoint.

## Current status

Current development release: **V1.1 — Structured Physical Materialization**.

The core search is architecture-agnostic. Model-family behavior belongs in a
factory and backend adapter; the generic runner does not contain DAV2,
ResNet, DistilBERT, or language-model assumptions.

## Quick start

From the repository root:

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

Run the interactive walkthrough:

```bash
python -m demo.walkthrough --family all
```

Run a complete demo directly:

```bash
python -m neuralsieve.prune \
  --config demo/config_resnet_prune.yaml \
  --visual
```

The `--visual` dashboard reports the active search phase, current structural
component, granularity, beam progress, protected components, and dependency
paths. It is a view of the actual search events, not a simulated animation.

## Included model demos

| Family | Task | Command/config |
|---|---|---|
| ResNet-18 | ImageNet dog-superclass recognition | `demo/config_resnet_prune.yaml` |
| Depth Anything V2 Small | Relative monocular depth preservation | `demo/config_dav2_prune.yaml` |
| DistilBERT | SST-2 sentiment classification | `demo/config_distilbert_prune.yaml` |
| SmolLM2-360M | User-defined arithmetic specialization | `demo/config_smollm_adaptive.yaml` |

Run any family through the walkthrough:

```bash
python -m demo.walkthrough --family resnet_imagenet --run --clear
python -m demo.walkthrough --family dav2 --run --clear
python -m demo.walkthrough --family distilbert --run --clear
python -m demo.walkthrough --family smollm --run --clear
```

`--clear` removes only the walkthrough-generated files and exact demo output
paths. It does not delete historical NeuralSieve experiments.

### DAV2 setup

The self-contained DAV2 demo downloads its external model code and checkpoint:

```bash
python -m demo.setup_dav2
CUDA_VISIBLE_DEVICES=0 \
python -m neuralsieve.prune \
  --config demo/config_dav2_prune.yaml \
  --visual
```

The DAV2 demo explicitly requires CUDA and reports the selected model/input
devices. It uses cached preprocessing and configurable grouped inference:

```yaml
inference_batch_size: 4
cache_preprocessed_inputs: true
```

Keep the batch size modest when xFormers is unavailable; standard attention can
make very large image batches inefficient.

### DistilBERT setup

The DistilBERT demo requires Hugging Face Transformers and Datasets:

```bash
python -m pip install transformers datasets
python -m neuralsieve.prune \
  --config demo/config_distilbert_prune.yaml \
  --visual
```

The model and SST-2 validation data are downloaded on first use unless already
available in the configured Hugging Face cache.

## User-defined evaluator workflow

An experiment config connects five things:

```text
model checkpoint + data
          ↓
user factory
          ↓
model backend ── physical materializer
          ↓
user evaluator
          ↓
SQLite candidate catalog + manifest + dependency analysis
```

A factory returns:

```python
{
    "model": model,
    "backend": backend,
    "evaluator": evaluator,
    "samples": samples,
}
```

A backend implements the architecture-specific operations:

```python
class MyBackend:
    def predict(self, model, sample): ...
    def materialize(self, model, component_ids): ...
    def discover_components(self, model, granularity=0): ...
```

The evaluator defines what behavior should survive. It may return any raw
metrics, plus the scalar `evaluator_quality` used by the generic search when
ranking candidates. Preserve the full metric vector when a scalar would hide
important capability differences.

Minimal config shape:

```yaml
runner: neuralsieve.prune:run_from_config
factory: my_project.prune_adapter:build

task_identifier: my_task
contract_id: my_contract_v1
database: results/my_task.sqlite3
output: results/my_task

search:
  granularity: 5
  screen_samples: all
  promotion_depth: 4
  beam_width: 4
  branch_factor: 8
```

Then run:

```bash
python -m neuralsieve.prune --config path/to/config.yaml --visual
```

## Search outputs

Each run retains measured evidence instead of deleting candidates that fail a
threshold. Typical outputs include:

```text
results/my_task/
├── prune_manifest.json
├── beam_results.json
└── dependency_analysis/
    ├── dependency_graph.json
    ├── candidate_paths.json
    ├── protected_components.json
    └── refinement_decisions.json
```

The SQLite database stores candidate metrics, structural modifications,
parameter counts, physical materialization status, evaluator identity, sample
count, provenance, and cache-compatible configuration hashes.

Adaptive analysis can produce a conservative keep list for a follow-up run:

```yaml
adaptive_refinement:
  enabled: true
  keep_list: results/my_task/dependency_analysis/protected_components.json
```

Use a new database for a scientifically distinct follow-up experiment. Cached
measurements are evidence and are never silently overwritten.

## Research principles

NeuralSieve follows these principles:

1. The evaluator, not a universal framework threshold, defines task quality.
2. Every attempted candidate is retained, including failures and near-failures.
3. Runtime ablation is distinguished from physical checkpoint reduction.
4. Parameter, compute, memory, latency, and I/O costs are separate quantities.
5. Importance is conditional on the current model state.
6. Behavioral association is not presented as mechanistic explanation.
7. Current structural experiments do not add fine-tuning, distillation, or
   recovery unless explicitly requested.
8. Paired comparisons use the same samples and preserve evaluator provenance.

The long-form research direction and historical findings are documented in
[`NEURALSIEVE_RESEARCH_CONTEXT.md`](NEURALSIEVE_RESEARCH_CONTEXT.md).

## Repository guide

- [`neuralsieve/`](neuralsieve/) — generic framework, search, persistence,
  materialization, and dependency analysis;
- [`demo/`](demo/) — current end-to-end walkthroughs and configs;
- [`examples/`](examples/) — model-family adapters and historical experiments;
- [`tests/`](tests/) — framework and integration tests;
- [`AGENTS.md`](AGENTS.md) — contributor/research-development instructions.

Historical scripts named `run_v*`, `materialize_v*`, and older interaction
experiments are retained for reproducibility. New experiments should use the
unified `neuralsieve.prune` workflow.

## License

NeuralSieve is released under the MIT License. See [`LICENSE`](LICENSE).
