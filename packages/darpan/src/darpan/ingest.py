"""Ingest stage: validate a file and turn it into page images.

Security posture: the file type is decided from magic bytes, not the extension; PDFs are
rendered with pypdfium2 (no JavaScript is executed); page count and pixel count are capped.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Literal

from PIL import Image, ImageOps, ImageSequence

from darpan.schema import Source
from darpan.stage import StageContext
from darpan.types import LoadedDocument

MAX_PAGES = 50
MAX_PIXELS = 50_000_000
PDF_DPI = 150

Kind = Literal["pdf", "image"]


class UnsupportedFileError(ValueError):
    """The file is not a PDF or a decodable image, or it exceeds a safety limit."""


def detect_kind(data: bytes) -> Kind:
    """Classify by magic bytes. Raises :class:`UnsupportedFileError` for anything else."""
    if b"%PDF-" in data[:1024]:
        return "pdf"
    if data.startswith(
        (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF8", b"BM", b"II*\x00", b"MM\x00*")
    ) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        return "image"
    msg = "unsupported file type (expected PDF, PNG, JPEG, WebP, GIF, BMP or TIFF)"
    raise UnsupportedFileError(msg)


def _normalize(image: Image.Image) -> Image.Image:
    if image.width * image.height > MAX_PIXELS:
        msg = f"image too large: {image.width}x{image.height} exceeds {MAX_PIXELS} pixels"
        raise UnsupportedFileError(msg)
    return ImageOps.exif_transpose(image).convert("RGB")


def _load_images(data: bytes, max_pages: int) -> tuple[list[Image.Image], str | None]:
    try:
        with Image.open(io.BytesIO(data)) as img:
            media_type = Image.MIME.get(img.format or "")
            frames = [
                _normalize(frame.copy())
                for _, frame in zip(range(max_pages), ImageSequence.Iterator(img), strict=False)
            ]
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        msg = f"could not decode image: {exc}"
        raise UnsupportedFileError(msg) from exc
    return frames, media_type


def _render_pdf(data: bytes, max_pages: int, dpi: int) -> list[Image.Image]:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        msg = f"could not open PDF: {exc}"
        raise UnsupportedFileError(msg) from exc
    try:
        pages: list[Image.Image] = []
        for i in range(min(len(pdf), max_pages)):
            page = pdf[i]
            width, height = page.get_size()
            if width * height * (dpi / 72) ** 2 > MAX_PIXELS:
                msg = f"PDF page {i} is too large to render at {dpi} dpi"
                raise UnsupportedFileError(msg)
            pages.append(page.render(scale=dpi / 72).to_pil().convert("RGB"))
        return pages
    finally:
        pdf.close()


def load_bytes(
    data: bytes, filename: str, max_pages: int = MAX_PAGES, dpi: int = PDF_DPI
) -> LoadedDocument:
    """Validate and rasterize ``data``."""
    kind = detect_kind(data)
    media_type: str | None
    if kind == "pdf":
        pages = _render_pdf(data, max_pages, dpi)
        media_type = "application/pdf"
    else:
        pages, media_type = _load_images(data, max_pages)
    if not pages:
        msg = "file contains no pages"
        raise UnsupportedFileError(msg)
    return LoadedDocument(
        source=Source(
            filename=filename,
            sha256=hashlib.sha256(data).hexdigest(),
            media_type=media_type,
            size_bytes=len(data),
        ),
        pages=pages,
    )


class IngestStage:
    name = "ingest"
    version = "1"

    def __init__(self, max_pages: int = MAX_PAGES, dpi: int = PDF_DPI) -> None:
        self.max_pages = max_pages
        self.dpi = dpi

    def run(self, inp: Path, ctx: StageContext) -> LoadedDocument:
        return load_bytes(inp.read_bytes(), inp.name, self.max_pages, self.dpi)
