"""DistilBERT backend for the unified ``neuralsieve.prune`` workflow.

The evaluator remains user-owned; this adapter only loads the checkpoint,
prepares text samples, discovers structural units, and performs physical
layer/head/FFN-group surgery through :class:`DistilBERTMaterializer`.
"""

import os
from pathlib import Path

import torch

from .distilbert_materializer import DistilBERTMaterializer
from .evaluator import SentimentEvaluator


class DistilBERTPruneBackend:
    name = "distilbert_sequence_classifier"

    def __init__(self, tokenizer, materializer, device):
        self.tokenizer = tokenizer
        self.materializer = materializer
        self.device = device

    def predict(self, model, sample):
        encoded = self.tokenizer(
            sample["text"], return_tensors="pt", truncation=True
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            return model(**encoded).logits[0].detach().cpu()

    def materialize(self, model, component_ids):
        altered, metadata = self.materializer.materialize(model, component_ids)
        return altered.to(self.device).eval(), metadata

    def discover_components(self, model, granularity=0):
        all_components = self.materializer.discover_components(model)
        if granularity <= 1:
            return [component for component in all_components if ".attention." not in component and ".ffn." not in component]
        if granularity < 7:
            return [component for component in all_components if ".attention.head[" in component or ".ffn.group[" in component]
        return all_components

    def capabilities(self):
        return {
            "granularity_levels": {
                0: "transformer layers",
                5: "attention heads and 256-neuron FFN groups",
                10: "backend maximum",
            },
            "physical_materialization": True,
        }


def build(config):
    try:
        from datasets import load_dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "DistilBERT pruning requires transformers and datasets; "
            "install them with `pip install transformers datasets`."
        ) from exc

    model_name = config.get("model", "distilbert-base-uncased-finetuned-sst-2-english")
    cache_root = Path(config.get("cache_dir", "results/huggingface_cache")).resolve()
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_root / "datasets"))
    device_name = config.get("device", "auto")
    device = "cuda" if device_name == "auto" and torch.cuda.is_available() else device_name
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    split = config.get("dataset", {}).get("split", "validation")
    limit = int(config.get("sample_limit", 25))
    try:
        dataset = load_dataset(
            config.get("dataset", {}).get("name", "stanfordnlp/sst2"),
            split=f"{split}[:{limit}]",
        )
    except Exception as exc:
        raise RuntimeError(
            "Unable to load the SST-2 dataset. Check network access or the local "
            "Hugging Face cache, then rerun the same command."
        ) from exc

    samples = [
        {"text": row["sentence"], "label": int(row["label"])} for row in dataset
    ]
    return {
        "model": model,
        "backend": DistilBERTPruneBackend(
            tokenizer, DistilBERTMaterializer(), device
        ),
        "evaluator": SentimentEvaluator(),
        "samples": samples,
        "task_identifier": "text_sentiment_sst2",
        "contract_id": config.get("contract_id", "sentiment_sst2_v1"),
    }
