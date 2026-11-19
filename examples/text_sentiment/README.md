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
python -m examples.text_sentiment.run \
  --model distilbert-base-uncased-finetuned-sst-2-english \
  --limit 25
```

The model and SST-2 samples are downloaded by Hugging Face on first use. The
experiment writes standardized V1.1-style candidate records under
`results/text_sentiment/` and generates a searchable catalog.

## Replace the evaluator

Edit `evaluator.py` to define the behavior that must survive. NeuralSieve does
not decide that sentiment, accuracy, teacher similarity, or any other metric
is important; this file does.
