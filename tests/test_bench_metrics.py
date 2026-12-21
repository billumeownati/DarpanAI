import math
from typing import Any

import pytest

from darpan.schema import BBox
from darpan_bench.metrics import (
    OcrCounts,
    Token,
    cer,
    coco_ap,
    field_match,
    field_scores,
    iou,
    match_tokens,
    wer,
)


def box(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def test_cer_and_wer() -> None:
    assert cer("kitten", "sitting") == pytest.approx(3 / 6)
    assert cer("", "abc") == 3  # empty reference is clamped to length 1
    assert wer(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(1 / 3)
    assert wer(["a"], ["a"]) == 0


def test_iou() -> None:
    assert iou(box(0, 0, 10, 10), box(0, 0, 10, 10)) == 1
    assert iou(box(0, 0, 10, 10), box(20, 20, 30, 30)) == 0
    assert iou(box(0, 0, 10, 10), box(5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_match_tokens_is_one_to_one_and_prefers_best_overlap() -> None:
    ref = [Token("a", box(0, 0, 10, 10)), Token("b", box(20, 0, 30, 10))]
    pred = [
        Token("b", box(21, 0, 31, 10)),
        Token("a", box(0, 0, 10, 10)),
        Token("dup", box(0, 0, 10, 10)),
    ]
    assert sorted(match_tokens(ref, pred)) == [(0, 1), (1, 0)]


def test_ocr_counts_scores() -> None:
    ref = [Token("hello", box(0, 0, 50, 10)), Token("world", box(60, 0, 110, 10))]
    pred = [
        Token("hello", box(0, 0, 50, 10)),
        Token("w0rld", box(60, 0, 110, 10)),
        Token("extra", box(0, 50, 50, 60)),
    ]
    counts = OcrCounts()
    counts.add(ref, pred)
    s = counts.scores()
    assert s["det_recall"] == 1
    assert s["det_precision"] == pytest.approx(2 / 3)
    assert s["e2e_recall"] == 0.5
    assert s["cer_matched"] == pytest.approx(1 / 10)


def test_ocr_scores_non_exhaustive_reference_hides_precision() -> None:
    counts = OcrCounts()
    counts.add([Token("a", box(0, 0, 10, 10))], [Token("a", box(0, 0, 10, 10))])
    s = counts.scores(exhaustive=False)
    assert s["det_precision"] is None
    assert s["det_f1"] is None
    assert s["e2e_f1"] is None
    assert s["det_recall"] == 1


def _coco() -> dict[str, Any]:
    return {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 30, 30],
                "area": 900,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [50, 50, 20, 20],
                "area": 400,
                "iscrowd": 0,
            },
        ],
        "categories": [{"id": 1, "name": "A"}, {"id": 2, "name": "B"}],
    }


def test_coco_ap_perfect_and_wrong_class() -> None:
    gt = _coco()
    perfect: list[dict[str, Any]] = [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9},
        {"image_id": 1, "category_id": 2, "bbox": [50, 50, 20, 20], "score": 0.9},
    ]
    r = coco_ap(gt, perfect)
    assert r["map"] == pytest.approx(1.0)
    assert r["per_class"] == {"A": pytest.approx(1.0), "B": pytest.approx(1.0)}

    swapped = [{**d, "category_id": 3 - d["category_id"]} for d in perfect]
    assert coco_ap(gt, swapped)["map"] == 0
    # Class-agnostic scoring ignores the label, so the same boxes are perfect.
    assert coco_ap(gt, swapped, class_agnostic=True)["map"] == pytest.approx(1.0)


def test_coco_ap_no_detections() -> None:
    assert coco_ap(_coco(), [])["map"] == 0


def test_class_without_ground_truth_is_nan() -> None:
    gt = _coco()
    gt["categories"].append({"id": 3, "name": "C"})
    dets = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 30], "score": 0.9}]
    assert math.isnan(coco_ap(gt, dets)["per_class"]["C"])


def test_field_match_compares_amounts_as_decimals() -> None:
    assert field_match("total", "12.50", "12.5")
    assert not field_match("total", "12.50", "12.51")
    assert field_match("merchant_name", "ACME  Stores", "acme stores")


def test_field_scores() -> None:
    gold = [{"total": "10", "date": "2025-01-01"}, {"total": "20"}]
    pred = [{"total": "10", "date": "2025-02-02"}, {"total": "21"}]
    s = field_scores(gold, pred, ["total", "date"])
    assert s["total"]["precision"] == 0.5
    assert s["total"]["recall"] == 0.5
    assert s["date"]["f1"] == 0  # predicted but wrong
    assert s["micro"]["n_gold"] == 3
    assert s["micro"]["n_pred"] == 3


def test_render_preprocess_markdown_includes_every_section() -> None:
    from darpan_bench.report import render_preprocess_markdown

    methods = {
        "ocr_vote": {
            "model": "ocr-vote",
            "accuracy": 0.9,
            "ms_per_page": 3000.0,
            "per_source": {"funsd": 0.9},
        },
        "learned": {
            "model": "orientation@x",
            "accuracy": 0.98,
            "ms_per_page": 2.0,
            "per_rotation": {"0": 0.98, "90": 0.98, "180": 0.98, "270": 0.98},
            "per_source": {"funsd": 0.97},
            "accuracy_conf_ge_0.9": 0.99,
            "coverage_conf_ge_0.9": 0.9,
        },
    }
    results = {
        "environment": {"python": "3.12", "onnxruntime": "1.0"},
        "runs": [
            {"suite": "orientation", "n_pages": 10, "methods": methods},
            {
                "suite": "quality",
                "n_pages": 10,
                "methods": {
                    "heuristic": {"spearman": 0.5},
                    "learned": {"model": "q@x", "spearman": 0.86, "mae": 0.1},
                },
            },
            {
                "suite": "quality_validity",
                "n_pages": 5,
                "clean_det_recall": 0.95,
                "retained_recall": {"blur": {"0.25": 0.99, "0.5": 0.8}},
            },
        ],
    }
    md = render_preprocess_markdown(results)
    assert "## Orientation" in md
    assert "## Quality" in md
    assert "Does severity track OCR" in md
    assert "98.0" in md
    assert "0.860" in md
