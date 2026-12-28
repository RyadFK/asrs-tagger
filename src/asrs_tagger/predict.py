"""Tagging of new reports, with a sentence-level explanation."""

import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .metrics import sigmoid
from .train import encode, predict


class Tagger:
    def __init__(self, folder):
        folder = Path(folder)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "model")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder / "model", dtype=torch.float32
        ).to(self.device)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        self.temperature = metrics["temperature"]
        self.max_length = metrics["max_length"]
        self.labels = list(metrics["per_label"])
        self.thresholds = np.array([v["threshold"] for v in metrics["per_label"].values()])

    def probabilities(self, texts):
        ids, _ = encode(self.tokenizer, texts, self.max_length)
        return sigmoid(predict(self.model, self.tokenizer, ids, self.device) / self.temperature)

    def tag(self, text):
        p = self.probabilities([text])[0]
        found = [(self.labels[j], float(p[j])) for j in np.flatnonzero(p >= self.thresholds)]
        return sorted(found, key=lambda t: -t[1])

    def explain(self, text, label):
        """Drop in probability when each sentence is removed."""
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        variants = [" ".join(sentences[:i] + sentences[i + 1 :]) or " " for i in range(len(sentences))]
        p = self.probabilities([text] + variants)[:, self.labels.index(label)]
        return [(s, float(p[0] - q)) for s, q in zip(sentences, p[1:])]
