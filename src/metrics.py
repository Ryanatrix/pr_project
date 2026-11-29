"""Segmentation and uncertainty metrics.

q arrays are posterior marginals with the label axis FIRST: shape (K, H, W).
"""
from __future__ import annotations

import numpy as np


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice = 2|A ∩ B| / (|A| + |B|); defined as 1 when both masks are empty."""
    a, b = a.astype(bool), b.astype(bool)
    tot = a.sum() + b.sum()
    return 1.0 if tot == 0 else float(2.0 * (a & b).sum() / tot)


def entropy(q: np.ndarray) -> np.ndarray:
    """Shannon entropy of the per-pixel label distribution, in nats: -sum_k q_k log q_k."""
    return -(q * np.log(np.clip(q, 1e-12, 1.0))).sum(axis=0)


def unalikeability(q: np.ndarray) -> np.ndarray:
    """1 - sum_k q_k^2 : the probability that two independent draws disagree
    (the quantity Awate et al. take the square root of as their uncertainty)."""
    return 1.0 - (q ** 2).sum(axis=0)


def error_vs_entropy(q: np.ndarray, labels: np.ndarray, truth: np.ndarray,
                     mask: np.ndarray, n_bins: int = 5):
    """Is the model's uncertainty informative?  Bin brain pixels by entropy (equal-count
    bins) and report, per bin, the fraction of pixels whose MPM label is wrong.

    A useful uncertainty map has an error rate that rises from the first bin to the last.
    Returns a list of (mean_entropy, error_rate, n_pixels).
    """
    h = entropy(q)[mask]
    wrong = (labels[mask] != truth[mask]).astype(float)
    order = np.argsort(h)
    rows = []
    for idx in np.array_split(order, n_bins):
        rows.append((float(h[idx].mean()), float(wrong[idx].mean()), int(len(idx))))
    return rows


def precision_recall(pred: np.ndarray, truth: np.ndarray):
    """(precision, recall) of a predicted mask against the expert mask.

    Dice alone cannot tell *why* it is low: low recall = tumour is being missed,
    low precision = healthy tissue is being labelled as tumour."""
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = float((pred & truth).sum())
    precision = tp / pred.sum() if pred.sum() else 1.0
    recall = tp / truth.sum() if truth.sum() else 1.0
    return precision, recall


def brier_score(probability: np.ndarray, target: np.ndarray, mask=None) -> float:
    """Mean squared error of probabilistic predictions for a binary event."""
    probability = np.asarray(probability, dtype=float)
    target = np.asarray(target, dtype=float)
    if probability.shape != target.shape:
        raise ValueError("probability and target must have the same shape")
    valid = np.ones(probability.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != probability.shape:
        raise ValueError("mask must have the same shape as probability")
    if not valid.any():
        return float("nan")
    return float(np.mean((probability[valid] - target[valid]) ** 2))


def reliability_bins(probability: np.ndarray, target: np.ndarray, n_bins: int = 10, mask=None):
    """Equal-width reliability bins as (lower, upper, mean_probability, observed_rate, count).

    The last bin includes probability 1. Empty bins have NaN averages and count zero.
    """
    probability = np.asarray(probability, dtype=float)
    target = np.asarray(target, dtype=float)
    if probability.shape != target.shape:
        raise ValueError("probability and target must have the same shape")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    valid = np.ones(probability.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != probability.shape:
        raise ValueError("mask must have the same shape as probability")
    p = probability[valid]
    y = target[valid]
    if np.any((p < -1e-8) | (p > 1.0 + 1e-8)):
        raise ValueError("probabilities must lie in [0, 1]")
    p = np.clip(p, 0.0, 1.0)
    index = np.minimum((p * n_bins).astype(int), n_bins - 1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    result = []
    for b in range(n_bins):
        take = index == b
        count = int(take.sum())
        mean_p = float(p[take].mean()) if count else float("nan")
        observed = float(y[take].mean()) if count else float("nan")
        result.append((float(edges[b]), float(edges[b + 1]), mean_p, observed, count))
    return result
