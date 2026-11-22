# NeuralSieve demo

This is the compact demonstration of the current NeuralSieve workflow:

```text
user evaluator + model backend
        ↓
coarse-to-fine physical search
        ↓
SQLite candidate evidence
        ↓
dependency graph and adaptive keep candidates
        ↓
protected follow-up beam search
```

The demo uses `SmolLM2-360M-Instruct` and the arithmetic evaluator. The
evaluator is deliberately simple and user-replaceable; change the factory and
evaluator for another task or model family.

## First run

To walk a new user through evaluator creation, config creation, backend choice,
and the commands for every included model family:

```bash
python -m demo.walkthrough --family all
```

For the fully generated SmolLM demo, use `--run` to launch the real search:

```bash
python -m demo.walkthrough --family smollm --run --clear
```

`--clear` removes only the walkthrough's generated files, database, and result
directory. It does not touch any other NeuralSieve experiment.

The walkthrough pauses after showing the evaluator and config so a presenter
can explain each stage. Use `--no-pause` for an automated recording or test:

```bash
python -m demo.walkthrough --family smollm --run --clear --no-pause
```

All four model-family demos use the same `python -m neuralsieve.prune` entry
point and can show the live `--visual` TUI. The model-specific code is limited
to the factory/backend: it loads the model, prepares samples, discovers valid
structural units, and physically materializes candidates.

For the self-contained DAV2 showcase, download its code and checkpoint with:

```bash
python -m demo.setup_dav2
python -m demo.walkthrough --family dav2 --run --clear
```

The showcase uses the model repository's example images. The original NYU
configuration remains available for research evaluation.

The showcase uses `demo/config_dav2_prune.yaml` and does not depend on the
historical `results/legacy/` contract database or `run_v11.py`.

For the other unified family demos:

```bash
python -m demo.walkthrough --family resnet_imagenet
python -m demo.walkthrough --family distilbert
```

The direct commands are:

```bash
python -m neuralsieve.prune --config demo/config_resnet_prune.yaml --visual
python -m neuralsieve.prune --config demo/config_distilbert_prune.yaml --visual
```

The DistilBERT demo needs the model and SST-2 validation split available in the
local Hugging Face cache, or network access on its first run.

The walkthrough writes its generated evaluator and config under
`demo/walkthrough/`.

From the repository root on a machine with the model cached:

```bash
CUDA_VISIBLE_DEVICES=0 \
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m neuralsieve.prune \
  --config demo/config_smollm_adaptive.yaml \
  --visual
```

The run writes every measured candidate to SQLite and creates:

```text
results/demo_smollm_adaptive/
├── prune_manifest.json
├── beam_results.json
└── dependency_analysis/
    ├── dependency_graph.json
    ├── candidate_paths.json
    ├── protected_components.json
    └── refinement_decisions.json
```

## Protected follow-up run

After the first run, use the generated keep list in a new configuration. This
preserves the original evidence and makes the next beam avoid components that
became conditionally important:

```yaml
adaptive_refinement:
  enabled: true
  keep_list: results/demo_smollm_adaptive/dependency_analysis/protected_components.json
```

Always use a new database for the follow-up run. Cached candidates are evidence
and are never overwritten.

## What the demo demonstrates

- evaluator-authoritative search;
- physical, not merely runtime, structural materialization;
- complete candidate retention in SQLite;
- conditional importance and dependency paths;
- conservative keep-list generation;
- backend-relative granularity;
- resumable and cache-aware experiments;
- a live terminal dashboard with `--visual`.

The demo is a research workflow, not a claim that every model can reach a
fixed compression target. Quality, compression, and the capacity cliff are
task- and backend-dependent.
