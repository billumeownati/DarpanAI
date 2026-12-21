"""Orientation and quality suites (Phase 3, M1). All pages come from the held-out test split."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from darpan.calibration import spearman
from darpan.ocr import RapidOcrEngine
from darpan.orient import OrientationEngine, rotate_cw
from darpan.quality import QualityEngine, heuristic_quality
from darpan_bench.data import OcrSample
from darpan_bench.metrics import OcrCounts, Token
from darpan_ml.vision.degrade import DEGRADATIONS, apply, degrade
from darpan_ml.vision.sources import load_split


def test_pages(roots: list[Path], limit: int) -> list[tuple[str, Image.Image]]:
    """Full-resolution held-out pages, spread over sources (round-robin) so a cap keeps mix."""
    by_source: dict[str, list[tuple[str, Image.Image]]] = {}
    for source, image in load_split(roots, "test", long_side=10_000):
        by_source.setdefault(source, []).append((source, image))
    mixed: list[tuple[str, Image.Image]] = []
    while any(by_source.values()) and len(mixed) < limit:
        for pages in by_source.values():
            if pages and len(mixed) < limit:
                mixed.append(pages.pop(0))
    return mixed


class OcrVoteOrientation:
    """Baseline: OCR all four orientations and keep the one that reads the most text.

    Score is the sum over lines of ``confidence x characters``. It costs four OCR passes per
    page, which is why a small classifier is worth having. RapidOCR's own 180-degree line
    classifier is switched off here: left on, it reads upside-down text almost as well as
    upright text and the vote drops to near chance (40% against 67% on a 15-page probe).
    """

    model_id = "ocr-vote(rapidocr)"

    def __init__(self, engine: RapidOcrEngine) -> None:
        self.engine = engine

    def scores(self, upright: Image.Image) -> list[float]:
        """Reading score of the page at orientation 0..3 (clockwise from upright)."""
        return [
            sum(ln.conf * len(ln.text) for ln in self.engine.read(rotate_cw(upright, o)))
            for o in range(4)
        ]


def orientation_suite(
    pages: list[tuple[str, Image.Image]],
    learned: OrientationEngine | None,
) -> dict[str, Any]:
    """Accuracy of predicting the clockwise rotation of every page at all four rotations."""
    vote = OcrVoteOrientation(RapidOcrEngine(use_cls=False))
    results: dict[str, dict[str, Any]] = {}

    # OCR-vote: scores[o] is the reading score at orientation o. A page rotated by r shows the
    # orientations (o + r) % 4, and the vote picks r_hat = argmax; it is right when the upright
    # orientation scores highest, the same for every r.
    start = time.perf_counter()
    vote_correct: list[bool] = []
    for _, page in pages:
        s = vote.scores(page)
        vote_correct.append(int(np.argmax(s)) == 0)
    vote_ms = (time.perf_counter() - start) / max(len(pages), 1) * 1000.0 / 4  # per page-rotation
    results["ocr_vote"] = {
        "model": vote.model_id,
        "accuracy": float(np.mean(vote_correct)),
        "ms_per_page": vote_ms * 4,  # one decision costs four OCR passes
        "per_source": _by_source(pages, vote_correct),
    }

    if learned is not None:
        truth, pred, conf, src = [], [], [], []
        elapsed = 0.0
        for source, page in pages:
            for k in range(4):
                rotated = rotate_cw(page, k)
                start = time.perf_counter()
                p, c = learned.predict(rotated)
                elapsed += time.perf_counter() - start
                truth.append(k)
                pred.append(p)
                conf.append(c)
                src.append(source)
        t, p_, c_ = np.asarray(truth), np.asarray(pred), np.asarray(conf)
        ok = p_ == t
        results["learned"] = {
            "model": learned.model_id,
            "accuracy": float(ok.mean()),
            "ms_per_page": elapsed / max(len(t), 1) * 1000.0,
            "per_rotation": {str(90 * k): float(ok[t == k].mean()) for k in range(4)},
            "per_source": {s: float(ok[np.asarray(src) == s].mean()) for s in sorted(set(src))},
            "accuracy_conf_ge_0.9": float(ok[c_ >= 0.9].mean()) if (c_ >= 0.9).any() else None,
            "coverage_conf_ge_0.9": float((c_ >= 0.9).mean()),
        }
    return {"suite": "orientation", "n_pages": len(pages), "methods": results}


def _by_source(pages: list[tuple[str, Image.Image]], ok: list[bool]) -> dict[str, float]:
    out: dict[str, list[bool]] = {}
    for (source, _), flag in zip(pages, ok, strict=True):
        out.setdefault(source, []).append(flag)
    return {s: float(np.mean(v)) for s, v in sorted(out.items())}


def quality_suite(
    pages: list[tuple[str, Image.Image]], learned: QualityEngine | None, seed: int = 12345
) -> dict[str, Any]:
    """Rank correlation between predicted quality and the synthetic quality label."""
    rng = np.random.default_rng(seed)
    labels: list[float] = []
    heuristic: list[float] = []
    learned_scores: list[float] = []
    for _, page in pages:
        shrunk = page.copy()
        shrunk.thumbnail((768, 768), Image.Resampling.LANCZOS)  # same working size as training
        degraded, q, _ = degrade(shrunk, rng, max_ops=2)
        labels.append(q)
        heuristic.append(heuristic_quality(degraded).score or 0.0)
        if learned is not None:
            learned_scores.append(learned.score(degraded))
    lab = np.asarray(labels)
    out: dict[str, Any] = {
        "heuristic": {"spearman": spearman(lab, np.asarray(heuristic))},
    }
    if learned is not None:
        out["learned"] = {
            "model": learned.model_id,
            "spearman": spearman(lab, np.asarray(learned_scores)),
            "mae": float(np.abs(lab - np.asarray(learned_scores)).mean()),
        }
    return {"suite": "quality", "n_pages": len(pages), "methods": out}


def quality_validity_suite(
    samples: list[OcrSample],
    engine: RapidOcrEngine,
    severities: tuple[float, ...] = (0.25, 0.5, 0.75),
    log: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """OCR word recall of degraded pages relative to clean pages, per degradation and severity.

    If equal severities cost OCR very different amounts, ``quality = 1 - max severity`` is a
    crude label; this table says by how much.
    """

    def recall(images: list[Image.Image]) -> float:
        counts = OcrCounts()
        for sample, image in zip(samples, images, strict=True):
            pred = [Token(w.text, w.bbox) for ln in engine.read(image) for w in ln.words]
            counts.add(sample.tokens, pred)
        return counts.n_matched / max(counts.n_ref, 1)

    clean = [Image.open(s.image).convert("RGB") for s in samples]
    base = recall(clean)
    rows: dict[str, dict[str, float]] = {}
    for name in DEGRADATIONS:
        rows[name] = {}
        for sev in severities:
            degraded = [apply(im, name, sev, seed=i) for i, im in enumerate(clean)]
            rows[name][str(sev)] = recall(degraded) / max(base, 1e-9)
            log(f"  {name} {sev}: {rows[name][str(sev)]:.2f}")
    return {
        "suite": "quality_validity",
        "n_pages": len(samples),
        "clean_det_recall": base,
        "retained_recall": rows,
    }
