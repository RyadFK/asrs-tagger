"""Baselines: TF-IDF + logistic regression, and a fastText-like model.

    python -m asrs_tagger.baselines tfidf
    python -m asrs_tagger.baselines bow
"""

import argparse
import re
import zlib
from itertools import pairwise

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from torch import nn

from .data import TEXT_MODES, load
from .metrics import fit_thresholds, scores, sigmoid
from .runs import save_logits


def tfidf(train, val, test, alphas=(1.0, 0.25, 0.06, 0.015)):
    """TF-IDF (1-2 grams) + one-vs-rest logistic regression, alpha chosen on validation."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=300_000, sublinear_tf=True)
    x_train = vectorizer.fit_transform(train[0])
    x_val, x_test = vectorizer.transform(val[0]), vectorizer.transform(test[0])
    best_f1, best = -1.0, None
    for alpha in alphas:
        model = OneVsRestClassifier(LogisticRegression(alpha=alpha, max_iter=1000), n_jobs=-1)
        model.fit(x_train, train[1])
        z = model.decision_function(x_val)
        p = sigmoid(z)
        f1 = scores(val[1], p, fit_thresholds(val[1], p))["macro_f1"]
        print(f"alpha {alpha}: validation macro-F1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, best = f1, [z, model.decision_function(x_test)]
    return best


def hash_ngrams(text, buckets):
    """Hash unigrams and bigrams into buckets (crc32: hash() is not stable between runs)."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    grams = words + [f"{a} {b}" for a, b in pairwise(words)]
    return [zlib.crc32(g.encode()) % buckets for g in grams] or [0]


class BagOfNgrams(nn.Module):
    """fastText-like: mean of the n-gram embeddings + linear layer."""

    def __init__(self, n_labels, buckets, dim=100):
        super().__init__()
        self.embedding = nn.EmbeddingBag(buckets, dim, mode="mean", sparse=True)
        self.linear = nn.Linear(dim, n_labels)

    def forward(self, ids, offsets):
        return self.linear(self.embedding(ids, offsets))


def bag_of_ngrams(train, val, test, epochs=10, lr=0.05, batch=64, buckets=2**20, seed=0):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BagOfNgrams(train[1].shape[1], buckets).to(device)
    # Adam was far too slow on 1M embeddings, Adagrad handles sparse gradients
    optimizer = torch.optim.Adagrad(model.parameters(), lr=lr)
    encoded = [[torch.tensor(hash_ngrams(t, buckets)) for t in part[0]] for part in (train, val, test)]

    def collate(docs):
        offsets = torch.tensor([0] + [len(d) for d in docs[:-1]]).cumsum(0)
        return torch.cat(docs).to(device), offsets.to(device)

    def predict(docs):
        model.eval()
        with torch.no_grad():
            chunks = [docs[i : i + 512] for i in range(0, len(docs), 512)]
            return torch.cat([model(*collate(c)) for c in chunks]).cpu().numpy()

    y_train = torch.tensor(train[1])
    best_loss, best = np.inf, None
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(encoded[0])).split(batch):
            logits = model(*collate([encoded[0][i] for i in idx]))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y_train[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        z = predict(encoded[1])
        val_loss = np.mean(np.logaddexp(0, z) - val[1] * z)
        print(f"epoch {epoch + 1}: validation loss {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss, best = val_loss, [z, predict(encoded[2])]
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["tfidf", "bow"])
    p.add_argument("--data", default="data/processed")
    p.add_argument("--runs", default="runs")
    p.add_argument("--text", choices=TEXT_MODES, default="narrative")
    p.add_argument("--limit", type=int, help="use only N reports per split, for a quick check")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    parts = [load(a.data, s, a.text, a.limit) for s in ("train", "val", "test")]
    val_z, test_z = tfidf(*parts) if a.model == "tfidf" else bag_of_ngrams(*parts, seed=a.seed)
    save_logits(a.runs, a.model, a.text, a.seed, (val_z, parts[1][1]), (test_z, parts[2][1]),
                {"n_train": len(parts[0][0]), "limit": a.limit})


if __name__ == "__main__":
    main()
