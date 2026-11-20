# NeuralSieve text sentiment example

This is a new use case: specializing a pretrained language model to preserve
sentiment classification behavior. The evaluator is intentionally local to
this example and is the part a researcher is expected to replace.

## Setup

```bash
pip install transformers datasets
```

## Run

```bash
python -m neuralsieve.prune \
  --config demo/config_distilbert_prune.yaml \
  --visual
```

The model and SST-2 samples are downloaded by Hugging Face on first use. The
experiment writes every candidate to SQLite under
`results/demo_distilbert_prune.sqlite3` and emits the standard prune manifest.
The older `run.py` and `run_pruning.py` scripts remain available for historical
reproduction.

## Replace the evaluator

Edit `evaluator.py` to define the behavior that must survive. NeuralSieve does
not decide that sentiment, accuracy, teacher similarity, or any other metric
is important; this file does.
