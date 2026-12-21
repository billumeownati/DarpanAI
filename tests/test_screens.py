from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from darpan.taxonomy import CLASSES
from darpan_bench import screens

SOURCES = Path("benchmarks/screens_sources.yaml")


def test_source_list_is_valid_and_deduplicated() -> None:
    sources = screens.load_sources(SOURCES)
    assert {s.label for s in sources} <= set(CLASSES)
    assert "payment_confirmation" not in {s.label for s in sources}  # synthetic only, never scraped
    keys = [(s.label, s.slug) for s in sources]
    assert len(keys) == len(set(keys))  # one file name per source
    assert all(s.url.startswith("https://") and s.license for s in sources)
    assert all(s.mobile for s in sources if s.label == "mobile_app")


def test_unknown_label_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "s.yaml"
    bad.write_text(
        "groups:\n  - label: not_a_class\n    license: x\n    urls: ['https://example.com']\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in the taxonomy"):
        screens.load_sources(bad)


def test_blank_detection_keeps_mostly_white_pages_with_text() -> None:
    blank = Image.new("RGB", (800, 600), "white")
    assert screens._looks_blank(blank)
    page = blank.copy()
    ImageDraw.Draw(page).rectangle((100, 100, 500, 140), fill="black")  # a heading-sized block
    assert not screens._looks_blank(page)


def test_load_images_reads_class_folders_only(tmp_path: Path) -> None:
    for name in ("web_page", "spreadsheet", "not_a_class"):
        (tmp_path / name).mkdir()
        Image.new("RGB", (40, 30), "white").save(tmp_path / name / "a.png")
    (tmp_path / "web_page" / "notes.txt").write_text("x", encoding="utf-8")
    labels = [label for label, _ in screens.load_images(tmp_path)]
    assert labels == ["spreadsheet", "web_page"]
