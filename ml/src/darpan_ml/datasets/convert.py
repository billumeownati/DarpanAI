"""Converters from source-dataset rows to the normalized formats.

Each converter takes an iterable of row dicts (as yielded by Hugging Face ``datasets``),
writes images under ``out_dir/images`` and returns the converted records, so it can be
tested without network access.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from darpan_ml.datasets.formats import DOCLAYNET_CATEGORIES, KieRecord


def _save_image(image: Image.Image, out_dir: Path, name: str) -> str:
    rel = f"images/{name}.png"
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path)
    return rel


def convert_funsd(
    rows: Iterable[dict[str, Any]], out_dir: Path, label_names: Sequence[str], prefix: str = "funsd"
) -> list[KieRecord]:
    """FUNSD rows (words, bboxes, ner_tags, image) to KIE records.

    The Hub copy stores boxes on a 0-1000 scale (LayoutLM convention), not in pixels, so they
    are rescaled to the saved image size.
    """
    records = []
    for i, row in enumerate(rows):
        image: Image.Image = row["image"]
        rec_id = f"{prefix}-{row.get('id', i)}"
        sx, sy = image.width / 1000, image.height / 1000
        records.append(
            KieRecord(
                id=rec_id,
                image=_save_image(image, out_dir, rec_id),
                width=image.width,
                height=image.height,
                words=list(row["words"]),
                boxes=[[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in row["bboxes"]],
                labels=[label_names[t] for t in row["ner_tags"]],
            )
        )
    return records


def _quad_to_box(quad: dict[str, float]) -> list[float]:
    xs = [quad[f"x{i}"] for i in range(1, 5)]
    ys = [quad[f"y{i}"] for i in range(1, 5)]
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def convert_cord(
    rows: Iterable[dict[str, Any]], out_dir: Path, prefix: str = "cord"
) -> list[KieRecord]:
    """CORD v2 rows (image, ground_truth JSON string) to KIE records.

    Word labels are CORD's line categories (e.g. ``menu.nm``); ``fields`` is ``gt_parse``.
    """
    records = []
    for i, row in enumerate(rows):
        image: Image.Image = row["image"]
        gt = json.loads(row["ground_truth"])
        words: list[str] = []
        boxes: list[list[float]] = []
        labels: list[str] = []
        for line in gt.get("valid_line", []):
            for word in line["words"]:
                words.append(word["text"])
                boxes.append(_quad_to_box(word["quad"]))
                labels.append(line["category"])
        rec_id = f"{prefix}-{i:05d}"
        records.append(
            KieRecord(
                id=rec_id,
                image=_save_image(image, out_dir, rec_id),
                width=image.width,
                height=image.height,
                words=words,
                boxes=boxes,
                labels=labels,
                fields=gt.get("gt_parse"),
            )
        )
    return records


def convert_doclaynet(
    rows: Iterable[dict[str, Any]], out_dir: Path, prefix: str = "doclaynet"
) -> dict[str, Any]:
    """DocLayNet v1.2 rows to a COCO detection dict.

    Source ``bboxes`` are already COCO ``[x, y, w, h]``; ``category_id`` is 1-based.
    """
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for i, row in enumerate(rows):
        image: Image.Image = row["image"]
        meta = row["metadata"]
        name = f"{prefix}-{i:05d}"
        images.append(
            {
                "id": i + 1,
                "file_name": _save_image(image, out_dir, name),
                "width": image.width,
                "height": image.height,
                "doc_category": meta.get("doc_category"),
                "collection": meta.get("collection"),
            }
        )
        for bbox, cat, area in zip(row["bboxes"], row["category_id"], row["area"], strict=True):
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": i + 1,
                    "category_id": int(cat),
                    "bbox": [float(v) for v in bbox],
                    "area": float(area),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(DOCLAYNET_CATEGORIES)],
    }


def write_jsonl(records: Iterable[KieRecord], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(rec.model_dump_json() + "\n")
            count += 1
    return count


def write_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")
