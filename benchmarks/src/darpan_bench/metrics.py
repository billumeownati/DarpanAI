"""Metrics: OCR (word detection + recognition), COCO detection AP, field extraction.

All aggregate scores are micro-averaged (counts are summed over samples first), so large
documents weigh more than small ones.
"""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from rapidfuzz.distance import Levenshtein

from darpan.schema import BBox


def cer(ref: str, hyp: str) -> float:
    """Character error rate: edit distance over reference length."""
    return Levenshtein.distance(ref, hyp) / max(len(ref), 1)


def wer(ref: Sequence[str], hyp: Sequence[str]) -> float:
    """Word error rate over token sequences."""
    return Levenshtein.distance(list(ref), list(hyp)) / max(len(ref), 1)


def iou(a: BBox, b: BBox) -> float:
    iw = min(a.x1, b.x1) - max(a.x0, b.x0)
    ih = min(a.y1, b.y1) - max(a.y0, b.y0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class Token:
    text: str
    bbox: BBox


def match_tokens(
    ref: Sequence[Token], pred: Sequence[Token], min_iou: float = 0.5
) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by descending IoU; ties go to the lowest indices.

    Returns ``(ref_idx, pred_idx)`` pairs.
    """
    pairs = sorted(
        ((-iou(r.bbox, p.bbox), i, j) for i, r in enumerate(ref) for j, p in enumerate(pred)),
    )
    used_r: set[int] = set()
    used_p: set[int] = set()
    matches = []
    for neg_score, i, j in pairs:
        if -neg_score < min_iou:
            break
        if i in used_r or j in used_p:
            continue
        used_r.add(i)
        used_p.add(j)
        matches.append((i, j))
    return matches


@dataclass
class OcrCounts:
    """Additive counters; sum them across samples, then call :meth:`scores`."""

    n_ref: int = 0
    n_pred: int = 0
    n_matched: int = 0
    n_exact: int = 0
    char_edits: int = 0
    char_total: int = 0

    def add(self, ref: Sequence[Token], pred: Sequence[Token], min_iou: float = 0.5) -> None:
        matches = match_tokens(ref, pred, min_iou)
        self.n_ref += len(ref)
        self.n_pred += len(pred)
        self.n_matched += len(matches)
        for i, j in matches:
            self.n_exact += ref[i].text == pred[j].text
            self.char_edits += Levenshtein.distance(ref[i].text, pred[j].text)
            self.char_total += len(ref[i].text)

    def scores(self, exhaustive: bool = True) -> dict[str, float | None]:
        """``exhaustive=False`` means the reference lists only some words (e.g. CORD's labeled
        words), so precision and F1 are undefined and reported as None."""
        recall = self.n_matched / self.n_ref if self.n_ref else 0.0
        precision = self.n_matched / self.n_pred if self.n_pred else 0.0
        e2e_recall = self.n_exact / self.n_ref if self.n_ref else 0.0
        e2e_precision = self.n_exact / self.n_pred if self.n_pred else 0.0

        def f1(p: float, r: float) -> float:
            return 2 * p * r / (p + r) if p + r else 0.0

        return {
            "det_recall": recall,
            "det_precision": precision if exhaustive else None,
            "det_f1": f1(precision, recall) if exhaustive else None,
            "e2e_recall": e2e_recall,
            "e2e_f1": f1(e2e_precision, e2e_recall) if exhaustive else None,
            "cer_matched": self.char_edits / self.char_total if self.char_total else 0.0,
        }


def coco_ap(
    gt: dict[str, Any], detections: list[dict[str, Any]], class_agnostic: bool = False
) -> dict[str, Any]:
    """COCO bbox AP. ``detections`` are ``{image_id, category_id, bbox=[x,y,w,h], score}``.

    Returns ``map`` (AP@[.5:.95]), ``ap50``, ``ap75`` and ``per_class`` (name to AP@[.5:.95]).
    With ``class_agnostic`` every box is one class, measuring region detection alone.
    """
    if class_agnostic:
        gt = {
            **gt,
            "annotations": [{**a, "category_id": 1} for a in gt["annotations"]],
            "categories": [{"id": 1, "name": "region"}],
        }
        detections = [{**d, "category_id": 1} for d in detections]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        if not detections:
            return {"map": 0.0, "ap50": 0.0, "ap75": 0.0, "per_class": {}}
        dt = coco.loadRes(detections)
        ev = COCOeval(coco, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    precision = ev.eval["precision"]  # [T, R, K, A, M]
    names = [c["name"] for c in sorted(gt["categories"], key=lambda c: c["id"])]
    per_class: dict[str, float] = {}
    for k, name in enumerate(names):
        p = precision[:, :, k, 0, 2]
        valid = p[p > -1]
        per_class[name] = float(valid.mean()) if valid.size else float("nan")
    return {
        "map": float(ev.stats[0]),
        "ap50": float(ev.stats[1]),
        "ap75": float(ev.stats[2]),
        "per_class": per_class,
    }


_MONEY_FIELDS = {"subtotal", "tax", "total"}


def _norm(field: str, value: str) -> str | Decimal:
    if field in _MONEY_FIELDS:
        try:
            return Decimal(value)
        except InvalidOperation:
            return value
    return re.sub(r"\s+", " ", value).strip().lower()


def field_match(field: str, gold: str, pred: str) -> bool:
    """Exact match after normalization (amounts compare as decimals)."""
    return _norm(field, gold) == _norm(field, pred)


def field_scores(
    gold: Sequence[dict[str, str]], pred: Sequence[dict[str, str]], fields: Sequence[str]
) -> dict[str, dict[str, float | int]]:
    """Per-field precision/recall/F1 over documents, plus a ``micro`` row.

    A field counts as a true positive when predicted and equal to gold; a wrong value is
    both a false positive and a false negative.
    """
    tp = dict.fromkeys(fields, 0)
    n_gold = dict.fromkeys(fields, 0)
    n_pred = dict.fromkeys(fields, 0)
    for g, p in zip(gold, pred, strict=True):
        for f in fields:
            has_g, has_p = f in g, f in p
            n_gold[f] += has_g
            n_pred[f] += has_p
            tp[f] += has_g and has_p and field_match(f, g[f], p[f])

    def row(t: int, ng: int, np_: int) -> dict[str, float | int]:
        prec = t / np_ if np_ else 0.0
        rec = t / ng if ng else 0.0
        return {
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "n_gold": ng,
            "n_pred": np_,
        }

    out = {f: row(tp[f], n_gold[f], n_pred[f]) for f in fields}
    out["micro"] = row(sum(tp.values()), sum(n_gold.values()), sum(n_pred.values()))
    return out
