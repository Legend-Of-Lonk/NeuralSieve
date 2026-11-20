# NeuralSieve lightweight LLM scope experiment

This experiment uses `Qwen/Qwen2.5-0.5B-Instruct` and defines a narrow scope:

> Solve simple arithmetic requests and return only the exact integer result.

Out-of-scope prompts are included so the evaluator measures whether unrelated
requests are refused instead of rewarding general-purpose helpfulness.

```bash
pip install transformers accelerate
python -m examples.llm_scope.run \
  --model Qwen/Qwen2.5-0.5B-Instruct
```

The evaluator is user-owned in `evaluator.py`. Replace it to define a different
scope, such as SQL generation, JSON extraction, a tool-call schema, or domain
specific support routing.

## Unified coarse-to-fine pruning

The current discovery, screening, promotion, and beam process can be run with
one command:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -m neuralsieve.prune --config examples/llm_scope/config_prune.yaml
```

For the current archive-ready workflow, use the demo configuration with the
live terminal dashboard:

```bash
python -m neuralsieve.prune \
  --config demo/config_smollm_adaptive.yaml \
  --visual
```

Set `adaptive_refinement.source_database` when a new run should derive a
conservative keep list from a previous experiment before starting its beam.
The generated `protected_components.json` is evidence-backed guidance, not a
universal guarantee; validate the resulting Pareto candidates with the same
task evaluator.

The config controls the backend-relative granularity (`0` is whole layers;
`8` exposes 32-neuron MLP slices for Qwen), cheap screening sample count,
promotion width, beam width, branch factor, and promotion depth. Every measured
candidate is retained in the configured SQLite database; promotion only changes
which candidates receive more expensive evaluation.

For CPU runs, use `screen_strategy: stratified` and
`promotion_strategy: high_recall`. This samples every coarse architectural
region, keeps near-ties, and can add deterministic random controls. On a
stronger machine, use:

```yaml
search:
  screen_strategy: exhaustive
  promotion_strategy: exhaustive
  atomic_budget: 0
  screen_samples: all
```

That evaluates every discovered atomic component and places every valid atomic
result in the beam pool. `beam_width`, `branch_factor`, and `promotion_depth`
still bound the combinatorial search, so set those explicitly when choosing
how close to brute force the run should be. `uncertainty_margin`,
`keep_top_per_region`, and `random_controls_per_region` only affect the
`high_recall` mode.

To use the same command for another model family, replace the `factory` with a
user-owned factory returning:

```python
{'model': model, 'backend': backend, 'evaluator': evaluator, 'samples': samples}
```

The backend must implement `predict`, `materialize`, and
`discover_components(model, granularity=...)`. Architecture-specific surgery
stays in that backend; task semantics stay in the evaluator.

Physical LLM materialization is intentionally a separate backend from
DistilBERT; causal-LM attention, MLP, KV-cache, and tied-output-weight shapes
must be handled by an architecture-aware backend.
