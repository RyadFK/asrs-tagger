"""Metrics, per-label thresholds and temperature scaling."""

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def fit_temperature(logits, y):
    """Temperature minimising the validation log-loss (T > 1: over-confident model)."""

    def log_loss(log_t):
        z = logits / np.exp(log_t)
        return np.mean(np.logaddexp(0, z) - y * z)

    return float(np.exp(minimize_scalar(log_loss, bounds=(-3, 3), method="bounded").x))


def fit_thresholds(y, p):
    """Best F1 threshold for each label."""
    thresholds = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        if y[:, j].sum() == 0:
            continue
        precision, recall, cuts = precision_recall_curve(y[:, j], p[:, j])
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        thresholds[j] = cuts[np.argmax(f1[:-1])]
    return thresholds


def calibration_error(y, p, bins=15):
    """ECE, all labels pooled."""
    y, p = y.ravel(), p.ravel()
    which = np.minimum((p * bins).astype(int), bins - 1)
    gaps = [abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean()
            for b in range(bins) if (which == b).any()]
    return float(sum(gaps))


def scores(y, p, thresholds):
    predicted = p >= thresholds
    both = (y.sum(0) > 0) & (y.sum(0) < len(y))  # AUC undefined otherwise
    return {
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, predicted, average="micro", zero_division=0)),
        "macro_auc": float(roc_auc_score(y[:, both], p[:, both], average="macro")),
        "macro_ap": float(average_precision_score(y[:, both], p[:, both], average="macro")),
    }


def bootstrap_macro_f1(y, p, thresholds, n=1000, seed=0):
    """95% bootstrap interval of the macro-F1."""
    rng = np.random.default_rng(seed)
    predicted = p >= thresholds
    hit, pred, true = y * predicted, predicted.astype(float), y
    values = []
    for _ in range(n):
        w = rng.multinomial(len(y), np.full(len(y), 1 / len(y)))
        f1 = 2 * (w @ hit) / np.maximum(w @ pred + w @ true, 1e-12)
        values.append(f1.mean())
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]
