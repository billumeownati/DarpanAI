import io
from pathlib import Path

import pytest
from PIL import Image

from darpan import ingest
from darpan.ingest import IngestStage, UnsupportedFileError, detect_kind, load_bytes
from darpan.stage import StageContext


def png_bytes(size: tuple[int, int] = (40, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def pdf_bytes(pages: int = 2) -> bytes:
    imgs = [Image.new("RGB", (200, 100), "white") for _ in range(pages)]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:])
    return buf.getvalue()


def test_detect_kind_uses_magic_bytes_not_extension() -> None:
    assert detect_kind(png_bytes()) == "image"
    assert detect_kind(pdf_bytes()) == "pdf"
    with pytest.raises(UnsupportedFileError):
        detect_kind(b"MZ\x90\x00 definitely an executable")


def test_load_png() -> None:
    doc = load_bytes(png_bytes(), "x.png")
    assert len(doc.pages) == 1
    assert doc.pages[0].size == (40, 30)
    assert doc.source.media_type == "image/png"
    assert len(doc.source.sha256) == 64


def test_pdf_renders_pages_and_respects_page_cap() -> None:
    doc = load_bytes(pdf_bytes(3), "x.pdf", max_pages=2)
    assert len(doc.pages) == 2
    assert doc.source.media_type == "application/pdf"


def test_corrupt_image_is_rejected() -> None:
    with pytest.raises(UnsupportedFileError):
        load_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage", "bad.png")


def test_oversized_image_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "MAX_PIXELS", 100)
    with pytest.raises(UnsupportedFileError, match="too large"):
        load_bytes(png_bytes((40, 30)), "big.png")


def test_ingest_stage_reads_a_path(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    path.write_bytes(png_bytes())
    doc = IngestStage().run(path, StageContext())
    assert doc.source.filename == "a.png"
