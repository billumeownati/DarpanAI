import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from darpan.ocr import RapidOcrEngine
from darpan.pipeline import BaselinePipeline

pytestmark = pytest.mark.models


def receipt_png() -> bytes:
    img = Image.new("RGB", (700, 400), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)
    draw.text((20, 20), "CORNER STORE", fill="black", font=font)
    draw.text((20, 90), "12/03/2025", fill="black", font=font)
    draw.text((20, 220), "TOTAL", fill="black", font=font)
    draw.text((480, 220), "118.00", fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_end_to_end_without_layout(ocr_pipeline: BaselinePipeline) -> None:
    doc = ocr_pipeline.parse_bytes(receipt_png(), "r.png")
    fields = {e.field: e.normalized for e in doc.entities}
    assert fields["total"] == "118.00"
    assert fields["date"] == "2025-03-12"
    assert set(doc.provenance.stage_timings_ms) == {"ingest", "ocr", "assemble", "kie_rules"}
    assert "rapidocr" in doc.provenance.model_ids["ocr"]
    # Every entity points at a region that exists in the document.
    region_ids = {r.id for p in doc.pages for r in p.regions}
    assert all(set(e.evidence) <= region_ids for e in doc.entities)


def test_pdf_input(ocr_pipeline: BaselinePipeline, tmp_path: Path) -> None:
    pdf = tmp_path / "r.pdf"
    Image.open(io.BytesIO(receipt_png())).save(pdf)
    doc = ocr_pipeline.parse_path(pdf)
    assert doc.source.media_type == "application/pdf"
    assert {e.field: e.normalized for e in doc.entities}["total"] == "118.00"


def test_blank_page_yields_empty_document(ocr_pipeline: BaselinePipeline) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), "white").save(buf, format="PNG")
    doc = ocr_pipeline.parse_bytes(buf.getvalue(), "blank.png")
    assert doc.pages[0].regions == []
    assert doc.entities == []


def test_layout_stage_adds_typed_regions() -> None:
    pytest.importorskip("transformers")
    pipeline = BaselinePipeline(layout=True)
    doc = pipeline.parse_bytes(receipt_png(), "r.png")
    assert "layout" in doc.provenance.stage_timings_ms
    assert doc.provenance.model_ids["layout"] == "docling-project/docling-layout-heron"
    assert doc.pages[0].regions


def test_quality_and_rotation_are_recorded(ocr_engine: RapidOcrEngine) -> None:
    pipeline = BaselinePipeline(layout=False, ocr_engine=ocr_engine, quality=True)
    doc = pipeline.parse_bytes(receipt_png(), "r.png")
    assert doc.quality is not None
    assert doc.quality.score is not None
    assert 0.0 < doc.quality.score <= 1.0
    assert doc.pages[0].rotation == 0
    assert "preprocess.quality" in doc.provenance.stage_timings_ms
