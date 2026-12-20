import json
from pathlib import Path

from PIL import Image

from darpan_ml.datasets import convert
from darpan_ml.datasets.eda import run_eda


def test_eda_report_from_tiny_dataset(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    quad = {"x1": 1, "y1": 1, "x2": 9, "y2": 1, "x3": 9, "y3": 5, "x4": 1, "y4": 5}
    gt = {"valid_line": [{"words": [{"quad": quad, "text": "5"}], "category": "total.total_price"}]}
    cord = convert.convert_cord(
        [{"image": Image.new("RGB", (30, 30)), "ground_truth": json.dumps(gt)}], processed / "cord"
    )
    convert.write_jsonl(cord, processed / "cord" / "records.jsonl")
    meta = {"id": "cord", "split": "train", "count": 1, "license": "x", "restriction": "permissive"}
    convert.write_json(meta, processed / "cord" / "summary.json")

    out = tmp_path / "docs" / "eda.md"
    run_eda(processed, out, tmp_path / "docs" / "eda")
    text = out.read_text("utf-8")
    assert "## CORD (KIE)" in text
    assert "1 documents" in text
    assert (tmp_path / "docs" / "eda" / "cord_labels.png").exists()
