import json
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from darpan_ml.datasets import convert
from darpan_ml.datasets.formats import DOCLAYNET_CATEGORIES, KieRecord
from darpan_ml.datasets.registry import (
    Restriction,
    get_spec,
    load_registry,
    render_license_table,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_registry_loads_with_unique_ids() -> None:
    specs = load_registry()
    assert len({s.id for s in specs}) == len(specs)
    assert get_spec("cord").ships_in_mit_weights


def test_unknown_dataset_raises() -> None:
    with pytest.raises(KeyError):
        get_spec("nope")


def test_research_only_data_cannot_back_unrestricted_weights() -> None:
    for spec in load_registry():
        if spec.restriction is not Restriction.PERMISSIVE:
            assert not spec.ships_in_mit_weights


def test_unverified_entries_are_never_marked_permissive() -> None:
    # Conservative rule: permissive requires a license text we actually read.
    for spec in load_registry():
        if spec.restriction is Restriction.PERMISSIVE:
            assert spec.verification.value == "confirmed", spec.id


def test_committed_license_doc_is_in_sync() -> None:
    doc = (REPO_ROOT / "docs" / "data-licenses.md").read_text(encoding="utf-8")
    assert doc.replace("\r\n", "\n") == render_license_table(load_registry())


def test_kie_record_requires_aligned_lengths() -> None:
    with pytest.raises(ValidationError):
        KieRecord(id="x", image="i.png", width=1, height=1, words=["a"], boxes=[], labels=["O"])


def test_convert_funsd(tmp_path: Path) -> None:
    rows = [
        {
            "id": "0",
            "image": Image.new("L", (20, 10)),
            "words": ["Name", ":"],
            "bboxes": [[1, 2, 5, 6], [6, 2, 7, 6]],
            "ner_tags": [3, 0],
        }
    ]
    [rec] = convert.convert_funsd(rows, tmp_path, ["O", "B-HEADER", "I-HEADER", "B-QUESTION"])
    assert rec.labels == ["B-QUESTION", "O"]
    # Source boxes are on a 0-1000 scale; they are rescaled to the 20x10 image.
    rows[0]["bboxes"] = [[500, 500, 1000, 1000], [0, 0, 100, 100]]
    [scaled] = convert.convert_funsd(rows, tmp_path, ["O", "B-HEADER", "I-HEADER", "B-QUESTION"])
    assert scaled.boxes == [[10.0, 5.0, 20.0, 10.0], [0.0, 0.0, 2.0, 1.0]]
    assert (rec.width, rec.height) == (20, 10)
    assert Image.open(tmp_path / rec.image).mode == "RGB"


def test_convert_cord_uses_quads_and_categories(tmp_path: Path) -> None:
    quad = {"x1": 10, "y1": 5, "x2": 30, "y2": 5, "x3": 30, "y3": 15, "x4": 10, "y4": 15}
    gt = {
        "gt_parse": {"total": {"total_price": "9"}},
        "valid_line": [{"words": [{"quad": quad, "text": "9"}], "category": "total.total_price"}],
    }
    rows = [{"image": Image.new("RGB", (40, 20)), "ground_truth": json.dumps(gt)}]
    [rec] = convert.convert_cord(rows, tmp_path)
    assert rec.boxes == [[10.0, 5.0, 30.0, 15.0]]
    assert rec.labels == ["total.total_price"]
    assert rec.fields == {"total": {"total_price": "9"}}


def test_convert_doclaynet_to_coco(tmp_path: Path) -> None:
    rows = [
        {
            "image": Image.new("RGB", (100, 100)),
            "metadata": {"doc_category": "manuals", "collection": "c"},
            "bboxes": [[1.0, 2.0, 30.0, 40.0], [5.0, 5.0, 10.0, 10.0]],
            "category_id": [10, 9],
            "area": [1200.0, 100.0],
        }
    ]
    coco = convert.convert_doclaynet(rows, tmp_path)
    assert [a["category_id"] for a in coco["annotations"]] == [10, 9]
    assert coco["images"][0]["doc_category"] == "manuals"
    assert [c["name"] for c in coco["categories"]] == list(DOCLAYNET_CATEGORIES)
    assert coco["categories"][9] == {"id": 10, "name": "Text"}
