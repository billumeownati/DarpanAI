"""Benchmark suites. Each returns a plain dict that is logged to MLflow and rendered to docs."""

from __future__ import annotations

import time
from typing import Any

from PIL import Image

from darpan.kie import extract_receipt_fields
from darpan.layout import HeronLayoutEngine
from darpan.ocr import RapidOcrEngine
from darpan.pipeline import BaselinePipeline
from darpan.schema import DarpanDoc
from darpan_bench.data import KIE_FIELDS, KieSample, OcrSample
from darpan_bench.metrics import OcrCounts, Token, coco_ap, field_scores


def ocr_suite(dataset: str, samples: list[OcrSample], engine: RapidOcrEngine) -> dict[str, Any]:
    counts = OcrCounts()
    elapsed = 0.0
    engine.read(
        Image.open(samples[0].image).convert("RGB")
    )  # warm-up: model loading is not latency
    for s in samples:
        image = Image.open(s.image).convert("RGB")
        start = time.perf_counter()
        lines = engine.read(image)
        elapsed += time.perf_counter() - start
        pred = [Token(w.text, w.bbox) for line in lines for w in line.words]
        counts.add(s.tokens, pred)
    exhaustive = all(s.exhaustive for s in samples)
    return {
        "suite": "ocr",
        "dataset": dataset,
        "n": len(samples),
        "model": engine.model_id,
        "exhaustive_reference": exhaustive,
        "metrics": counts.scores(exhaustive),
        "latency_s_per_page": elapsed / max(len(samples), 1),
        "counts": {k: getattr(counts, k) for k in ("n_ref", "n_pred", "n_matched", "n_exact")},
    }


def _heron_to_doclaynet(coco: dict[str, Any]) -> dict[str, int]:
    """Heron label (``list_item``) to DocLayNet category id, by normalized name."""
    return {c["name"].lower().replace("-", "_"): c["id"] for c in coco["categories"]}


def layout_suite(
    dataset: str, coco: dict[str, Any], image_root: Any, engine: HeronLayoutEngine
) -> dict[str, Any]:
    label_to_id = _heron_to_doclaynet(coco)
    detections: list[dict[str, Any]] = []
    elapsed = 0.0
    first = Image.open(image_root / coco["images"][0]["file_name"]).convert("RGB")
    engine.detect(first)  # warm-up: model loading is not latency
    for img in coco["images"]:
        image = Image.open(image_root / img["file_name"]).convert("RGB")
        start = time.perf_counter()
        # A low threshold keeps the long tail of the precision-recall curve for AP.
        raw = engine.detect(image, threshold=0.05)
        elapsed += time.perf_counter() - start
        for label, score, box in raw:
            if label in label_to_id:
                detections.append(
                    {
                        "image_id": img["id"],
                        "category_id": label_to_id[label],
                        "bbox": [box.x0, box.y0, box.width, box.height],
                        "score": score,
                    }
                )
    by_class = coco_ap(coco, detections)
    agnostic = coco_ap(coco, detections, class_agnostic=True)
    return {
        "suite": "layout",
        "dataset": dataset,
        "n": len(coco["images"]),
        "model": engine.model_id,
        "metrics": {
            "map": by_class["map"],
            "ap50": by_class["ap50"],
            "ap75": by_class["ap75"],
            "map_class_agnostic": agnostic["map"],
            "ap50_class_agnostic": agnostic["ap50"],
        },
        "per_class_ap": by_class["per_class"],
        "latency_s_per_page": elapsed / max(len(coco["images"]), 1),
    }


def kie_suite(
    dataset: str, samples: list[KieSample], pipeline: BaselinePipeline, mode: str
) -> dict[str, Any]:
    """``mode='end_to_end'`` runs OCR then the rules; ``'oracle'`` runs the rules on ground-truth
    words, isolating rule quality from OCR errors (needs a DarpanDoc label)."""
    pred: list[dict[str, str]] = []
    gold: list[dict[str, str]] = []
    elapsed = 0.0
    if mode != "oracle":
        pipeline.parse_path(samples[0].image)  # warm-up: model loading is not latency
    for s in samples:
        start = time.perf_counter()
        if mode == "oracle":
            assert s.label is not None, "oracle mode needs DarpanDoc labels"
            doc = DarpanDoc.model_validate_json(s.label.read_text("utf-8"))
            entities = extract_receipt_fields(doc.model_copy(update={"entities": []}))
        else:
            entities = pipeline.parse_path(s.image).entities
        elapsed += time.perf_counter() - start
        pred.append({e.field: e.normalized or e.value for e in entities})
        gold.append(s.gold)
    # Score only the fields this dataset annotates.
    fields = [f for f in KIE_FIELDS if any(f in g for g in gold)]
    return {
        "suite": "kie",
        "dataset": dataset,
        "mode": mode,
        "n": len(samples),
        "metrics": field_scores(gold, pred, fields),
        "latency_s_per_doc": elapsed / max(len(samples), 1),
    }
