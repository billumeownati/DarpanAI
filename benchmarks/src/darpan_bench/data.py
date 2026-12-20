"""Loaders for the processed datasets produced by ``dvc repro data``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from darpan.kie import find_amounts
from darpan.schema import BBox, DarpanDoc
from darpan_bench.metrics import Token

KIE_FIELDS = ("merchant_name", "date", "subtotal", "tax", "total")
CORD_FIELD_MAP = {
    ("total", "total_price"): "total",
    ("sub_total", "subtotal_price"): "subtotal",
    ("sub_total", "tax_price"): "tax",
}


@dataclass
class OcrSample:
    id: str
    image: Path
    tokens: list[Token]
    exhaustive: bool


@dataclass
class KieSample:
    id: str
    image: Path
    gold: dict[str, str]
    label: Path | None = None  # DarpanDoc ground truth, when the source provides one


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _doc_tokens(doc: DarpanDoc) -> list[Token]:
    return [
        Token(w.text, w.bbox)
        for page in doc.pages
        for region in page.regions
        for line in region.lines
        for w in line.words
    ]


def _synth_gold(doc: DarpanDoc) -> dict[str, str]:
    gold: dict[str, str] = {}
    for e in doc.entities:
        if e.field in KIE_FIELDS and e.field not in gold:
            gold[e.field] = e.normalized or e.value
    return gold


def load_synth_ocr(root: Path, limit: int | None = None) -> list[OcrSample]:
    samples = []
    for row in _jsonl(root / "index.jsonl")[:limit]:
        doc = DarpanDoc.model_validate_json((root / row["label"]).read_text("utf-8"))
        samples.append(OcrSample(row["id"], root / row["image"], _doc_tokens(doc), exhaustive=True))
    return samples


def load_synth_kie(root: Path, limit: int | None = None) -> list[KieSample]:
    samples = []
    for row in _jsonl(root / "index.jsonl")[:limit]:
        label = root / row["label"]
        doc = DarpanDoc.model_validate_json(label.read_text("utf-8"))
        samples.append(KieSample(row["id"], root / row["image"], _synth_gold(doc), label))
    return samples


def _records_ocr(root: Path, limit: int | None, exhaustive: bool) -> list[OcrSample]:
    return [
        OcrSample(
            r["id"],
            root / r["image"],
            [
                Token(w, BBox(x0=b[0], y0=b[1], x1=b[2], y1=b[3]))
                for w, b in zip(r["words"], r["boxes"], strict=True)
            ],
            exhaustive,
        )
        for r in _jsonl(root / "records.jsonl")[:limit]
    ]


def load_funsd_ocr(root: Path, limit: int | None = None) -> list[OcrSample]:
    """FUNSD lists every word, so precision is meaningful."""
    return _records_ocr(root, limit, exhaustive=True)


def load_cord_ocr(root: Path, limit: int | None = None) -> list[OcrSample]:
    """CORD's ``valid_line`` lists only words that belong to labeled fields (recall only)."""
    return _records_ocr(root, limit, exhaustive=False)


def load_cord_kie(root: Path, limit: int | None = None) -> list[KieSample]:
    samples = []
    for r in _jsonl(root / "records.jsonl")[:limit]:
        gold: dict[str, str] = {}
        for (group, key), field in CORD_FIELD_MAP.items():
            raw = ((r.get("fields") or {}).get(group) or {}).get(key)
            amounts = find_amounts(str(raw)) if raw else []
            if amounts:
                gold[field] = format(amounts[0][1], "f")
        samples.append(KieSample(r["id"], root / r["image"], gold))
    return samples


def load_doclaynet(root: Path, limit: int | None = None) -> tuple[dict[str, Any], Path]:
    """COCO dict restricted to the first ``limit`` images, and the image root."""
    coco = json.loads((root / "annotations.json").read_text("utf-8"))
    images = coco["images"][:limit]
    keep = {i["id"] for i in images}
    coco["images"] = images
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
    return coco, root
