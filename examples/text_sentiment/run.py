"""Fresh-user text sentiment experiment entry point."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('HF_HOME', str(Path('results/huggingface_cache').resolve()))
os.environ.setdefault('HF_DATASETS_CACHE', str(Path('results/huggingface_cache/datasets').resolve()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased-finetuned-sst-2-english")
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    try:
        from datasets import load_dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("This example requires transformers and datasets. Run: pip install transformers datasets") from exc
    try:
        from .evaluator import SentimentEvaluator
    except ImportError:
        from evaluator import SentimentEvaluator
    try:
        dataset = load_dataset("stanfordnlp/sst2", split=f"validation[:{args.limit}]")
    except Exception as exc:
        raise SystemExit("Unable to download SST-2. Check network access, then retry; HF_TOKEN is optional for this public dataset.") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    samples = [{"text": row["sentence"], "label": row["label"]} for row in dataset]
    outputs = []
    import torch
    with torch.no_grad():
        for sample in samples:
            encoded = tokenizer(sample["text"], return_tensors="pt", truncation=True)
            outputs.append(int(model(**encoded).logits.argmax(-1).item()))
    metrics = SentimentEvaluator().evaluate(outputs, outputs, samples)
    output = Path("results/text_sentiment"); output.mkdir(parents=True, exist_ok=True)
    (output / "baseline.json").write_text(json.dumps({"model": args.model, "metrics": metrics, "sample_count": len(samples)}, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Next step: connect this user evaluator to a registered text-model materializer before pruning.")


if __name__ == "__main__":
    main()
