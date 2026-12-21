"""Typed values passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field

from PIL import Image

from darpan.schema import BBox, Classification, Quality, RegionType, Source, Word


@dataclass
class LoadedDocument:
    """Output of ingest: the source identity plus one RGB image per page."""

    source: Source
    pages: list[Image.Image]
    rotations: list[int] = field(default_factory=list)  # degrees applied per page (CCW)
    quality: Quality | None = None
    classification: Classification | None = None


@dataclass
class OcrLine:
    text: str
    bbox: BBox
    conf: float
    words: list[Word] = field(default_factory=list)


@dataclass
class DetectedRegion:
    type: RegionType
    bbox: BBox
    conf: float


@dataclass
class AnalyzedDocument:
    """Images plus per-page OCR lines and (optionally) detected layout regions."""

    source: Source
    pages: list[Image.Image]
    lines: list[list[OcrLine]] = field(default_factory=list)
    regions: list[list[DetectedRegion]] | None = None
    model_ids: dict[str, str] = field(default_factory=dict)
    rotations: list[int] = field(default_factory=list)
    quality: Quality | None = None
    classification: Classification | None = None
