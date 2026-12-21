"""Calibration and out-of-distribution scoring on logits (numpy only).

- :func:`ece` measures confidence-vs-accuracy gaps in equal-width bins.
- :func:`fit_temperature` learns one scalar T on held-out logits (post-hoc temperature scaling).
- :func:`energy` is the energy-based OOD score (higher = more likely out of distribution).
- :func:`auroc` ranks in-distribution against OOD scores.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def softmax(logits: Array, temperature: float = 1.0) -> Array:
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def ece(probs: Array, labels: NDArray[np.int_], bins: int = 15) -> float:
    """Expected calibration error of top-1 predictions."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in itertools.pairwise(edges):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def nll(logits: Array, labels: NDArray[np.int_], temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, None)).mean())


def fit_temperature(logits: Array, labels: NDArray[np.int_]) -> float:
    """Temperature minimizing NLL on held-out logits (golden-section search on log T)."""
    lo, hi = np.log(0.05), np.log(20.0)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fa, fb = nll(logits, labels, float(np.exp(a))), nll(logits, labels, float(np.exp(b)))
    for _ in range(60):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - phi * (hi - lo)
            fa = nll(logits, labels, float(np.exp(a)))
        else:
            lo, a, fa = a, b, fb
            b = lo + phi * (hi - lo)
            fb = nll(logits, labels, float(np.exp(b)))
    return float(np.exp((lo + hi) / 2.0))


def energy(logits: Array, temperature: float = 1.0) -> NDArray[np.float64]:
    """Energy score ``-T * logsumexp(logits / T)``; in-distribution inputs score lower."""
    z = np.asarray(logits, dtype=np.float64) / temperature
    m = z.max(axis=-1)
    return np.asarray(-temperature * (m + np.log(np.exp(z - m[:, None]).sum(axis=-1))))


def auroc(in_scores: NDArray[np.float64], ood_scores: NDArray[np.float64]) -> float:
    """P(OOD score > in-distribution score), ties counted half (Mann-Whitney U)."""
    if len(in_scores) == 0 or len(ood_scores) == 0:
        return float("nan")
    scores = np.concatenate([in_scores, ood_scores])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks over ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n_out = len(ood_scores)
    u = ranks[len(in_scores) :].sum() - n_out * (n_out + 1) / 2.0
    return float(u / (len(in_scores) * n_out))


def _ranks(x: NDArray[np.float64]) -> NDArray[np.float64]:
    order = x.argsort(kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Spearman rank correlation (average ranks for ties); NaN if either input is constant."""
    ra, rb = _ranks(np.asarray(a, dtype=np.float64)), _ranks(np.asarray(b, dtype=np.float64))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])
