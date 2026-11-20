# Examples

NeuralSieve's canonical physical-search entry point is:

```bash
python -m neuralsieve.prune --config PATH_TO_CONFIG.yaml --visual
```

Each current model family provides a factory and backend. The factory owns
model loading, samples, and the user evaluator. The backend owns discovery,
prediction, and physically valid materialization.

## Current reference examples

| Directory | Use | Current entry point |
|---|---|---|
| `llm_scope/` | Causal-LM task specialization | `demo/config_smollm_adaptive.yaml` |
| `classification/` | ImageNet class specialization | `classification/config_dog_prune_staged.yaml` |
| `text_sentiment/` | DistilBERT sentiment specialization | `demo/config_distilbert_prune.yaml` |
| `depth_real/` | DAV2 physical materialization reference | `demo/config_dav2_prune.yaml` |

## Historical experiments

Files named `run_v*`, `report_v*`, `materialize_v*`, and the earlier LLM
interaction scripts preserve prior research stages. They remain useful for
reproducing historical results, but new experiments should use the unified
`neuralsieve.prune` workflow where a backend is available.

## Backend contract

A user-owned factory returns:

```python
{
    "model": model,
    "backend": backend,
    "evaluator": evaluator,
    "samples": samples,
}
```

The backend implements `predict`, `materialize`, and
`discover_components(model, granularity=...)`. This keeps model surgery out of
the framework core and lets each architecture expose only physically safe
granularity levels.
