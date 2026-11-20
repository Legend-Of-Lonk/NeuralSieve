# NeuralSieve

## Current demo workflow

The current archive-ready workflow is documented in [`demo/README.md`](demo/README.md).
It runs the unified physical search, retains every candidate in SQLite, builds
conditional dependency evidence, and can drive a protected follow-up beam:

```bash
python -m neuralsieve.prune \
  --config demo/config_smollm_adaptive.yaml \
  --visual
```

See [`examples/README.md`](examples/README.md) for the model-family examples
and the distinction between current backends and historical experiments.

Current development release: **V1.1 — Structured Physical Materialization**.

The core remains architecture-agnostic. Model-specific physical surgery belongs
behind backend materializers; DAV2 is the current reference backend, not a
generic framework assumption.

NeuralSieve is a task-aware experimental framework for discovering how much information can be removed from a model's problem representation while preserving researcher-defined capabilities. V0.4 can analyze a real external teacher without copying its source into this repository. The first live integration is Depth Anything V2 (DAV2), loaded from an external project path through a thin PyTorch-specific loader. DepthEspress remains external and is represented through the generic configuration/loading interfaces.

The core has no task names, tensor assumptions, ML dependency, or model-specific preprocessing. Specs describe information; adapters handle formats; transforms declare compatibility; evaluators define importance; requirements define acceptable degradation; every candidate is recorded as versioned JSONL. Future work may extend this toward information pruning, model profiling, structured pruning, distillation, hardware-aware compression, and learned search. Those are deliberately out of scope here.

The V0.2 output path is:

```text
original input -> input transform -> teacher -> output transform -> evaluator
```

V0.3 makes the complete candidate a `TransformPipeline` with ordered input and output transform lists. `ExhaustiveSearch` enumerates small bounded spaces deterministically; `GreedySearch` provides a simple pluggable alternative. Pipelines are canonicalized and hashed for caching and deduplication. Search optimizes representation proxies, not model weights.

The reference output remains the original teacher output after `OutputAdapter`. `OutputFieldSpec` describes named fields in a compound `OutputSpec`; `OutputTransform` implementations declare compatibility against that schema and may produce a candidate schema. Missing-field policy belongs to the evaluator.

Run the offline toy case with `python -m examples.toy_vision.run` and tests with `python -m unittest discover -s tests`.

```python
task = Task("my_task", teacher, samples, input_adapter, output_adapter, input_spec, output_spec)
runner = ExperimentRunner(task, evaluator, [Minimum("quality", .9)], result_path="results.jsonl")
baseline, records = runner.run([Resize(16), GaussianBlur(2)])
```

Requirements can be absolute (`Minimum("quality", .90)`, `Maximum("error", .10)`) or relative (`RelativeRetention("quality", .95)`, meaning candidate quality must be at least 95% of the baseline quality). `CostVector` contains input bits, output bits, and runtime. These are storage/resource proxies, not entropy or true information content. Unknown cost dimensions are `None` and are ignored for comparisons that cannot be made. The default result is a Pareto frontier; NeuralSieve does not choose a universal winner without an optional user objective.

Output ablation does not produce a smaller neural network; it identifies which output information the task requires and may later guide head removal, channel pruning, architecture reduction, student design, or distillation. Input costs prioritize logical representation size, so a grayscale transform is counted as one logical channel even if a later adapter expands it for runtime compatibility.

External model repositories are represented by `ExternalProjectSpec` and `NeuralSieveConfig`, including an absolute project path, optional module/factory/checkpoint, and adapter module. No external source is copied, imported, or loaded in V0.3; a future model loader can isolate any path-based import logic.

V0.4 adds `ModelLoader`, `LoadedModel`, and a loader registry. `DAV2Loader` temporarily adds the external DAV2 project to `sys.path` only while importing DAV2 modules, then restores the previous path. `DAV2InputAdapter` performs RGB conversion, official resize/normalization, tensor conversion, and device placement. `DAV2OutputAdapter` exposes a structured relative-depth field. The real evaluator compares correlation, normalized error, and gradient preservation; downsampled candidates are reconstructed to reference size for evaluation while stored representation size is recorded separately.

The depth evaluator retains the legacy pixel-gradient score for comparison but also reports gradient-magnitude correlation, spatially tolerant edge precision/recall/F1, native/2x/4x multi-scale gradient correlations, and deterministic ordinal preservation. Every metric is summarized across the dataset with mean, median, standard deviation, and worst-case values. Diagnostic exports are optional and are never used for pass/fail.

The live example is configured in `examples/depth_real/config.yaml`. Replace the placeholder absolute paths and run it with an environment containing DAV2 dependencies:

```bash
PYTHONPATH=/path/to/NeuralSieve python -m examples.depth_real.run --config examples/depth_real/config.yaml
```

Logical representation cost is distinct from teacher compute. If DAV2 resizes every input to its configured inference size, a smaller raw image can reduce logical input bits without reducing DAV2 inference cost. No metric-depth assumption is made; output metadata records relative-depth semantics.

V0.5 adds aggressive representation-search configuration, local pass/fail cross-products, task-contract serialization, and reversible coarse model profiling interfaces. `TorchHookProfiler` discovers DAV2 transformer blocks, attention modules, MLP groups, and decoder groups; hooks are removed after each ablation. A hook-based ablation leaves checkpoint weights and file size unchanged, so reports use parameter-equivalent removal only.

V0.5 still does not implement permanent pruning, checkpoint surgery, activation-driven decisions, training, fine-tuning, distillation, architecture search, hardware benchmarking, weight quantization, or real DepthEspress model loading.

## V0.6: measured tradeoffs and global search

V0.6 treats each run as a measured point `F(p) = (metrics, costs)`, not as a permanent pass/fail label. `ExperimentStore` persists raw measurements in SQLite, deduplicates by canonical configuration hash, and can re-evaluate named requirement profiles later without model inference. `evaluate_profile` exposes the measured capability envelope, while `global_pareto` finds nondominated points across all measured candidates.

`CandidateConfiguration` unifies input transforms, model modifications, and output transforms. `RandomSearch`, `NoveltySearch`, `StrategyMixer`, and the optional `SurrogateGuidedSearch` all share canonical duplicate detection. The surrogate uses a deterministic configuration encoder and tree ensembles when scikit-learn is available; with too little data or no dependency it disables itself cleanly. Its uncertainty is ensemble dispersion, not a formal Bayesian posterior.

The V0.6 toy benchmark is offline:

```bash
python3 -m examples.v06_toy_benchmark
```

Generated measurements can be reopened and queried with a different profile without rerunning inference. Cost savings are reported separately for input bits, output bits, parameters, and runtime; these are representation/resource proxies, not entropy and not a claim of globally optimal compression. Non-exhaustive results must be described as best measured/discovered candidates, because unexplored configurations remain.

## V1.1: physical candidate search and catalog

The DAV2 reference workflow can physically materialize whole-block and MLP-group reductions, evaluate every attempted candidate, and retain the measurements in SQLite. An unlimited resumable screening tranche is launched with:

```bash
python -m examples.depth_real.run_v11 \
  --config examples/depth_real/config.yaml \
  --contracts results/legacy/v06_measured_contracts.json \
  --contract balanced_contract --limit 1 --budget 0 --max-components 3
```

`--budget 0` means unlimited for the generated candidate tranche. Re-running the command resumes from cached candidate IDs. Rebuild the fast searchable catalog at any time, including while a search is still adding SQLite records:

```bash
python -m examples.depth_real.explore_v1 \
  --database results/databases/v11_model_experiments.sqlite3 \
  --output results/model_profile_v11/index.html
```

After screening, promote the nondominated quality/compression candidates to a larger paired evaluation and expand each seed with one additional compatible structural reduction. This pushes promising candidates beyond the original three-modification screen while preserving the one-image screening evidence:

```bash
python -m examples.depth_real.promote_v11 \
  --config examples/depth_real/config.yaml \
  --contracts results/legacy/v06_measured_contracts.json \
  --contract balanced_contract --screen-samples 1 --limit 25 --top 25
```

Use `--no-expand` when only a higher-sample re-evaluation of the seeds is wanted.

The catalog supports component search, operating-point and granularity filters, quality/removal bounds, quick views, and sorting by highest/lowest quality, highest/lowest removal, model size, or number of structural changes. Materialization and visual comparison remain on demand so the database can be searched before writing checkpoints.
