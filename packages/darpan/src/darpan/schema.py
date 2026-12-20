"""DarpanDoc: the canonical, versioned output of the DarpanAI pipeline.

Hierarchy: ``DarpanDoc -> pages[] -> regions[] -> lines[] -> words[]``, plus document-level
``tables``, ``entities``, ``pii``, ``forensics``, ``classification``, ``quality`` and
``provenance``. The schema follows semver (see ``SCHEMA_VERSION``) and is exported as JSON
Schema with ``darpan schema``.

Coordinates are pixels in the normalized page image, origin top-left.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "0.1.0"

Confidence = Annotated[float, Field(ge=0.0, le=1.0)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BBox(_Model):
    """Axis-aligned box ``(x0, y0)`` top-left to ``(x1, y1)`` bottom-right, in pixels."""

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.x1 < self.x0 or self.y1 < self.y0:
            msg = "bbox must satisfy x1 >= x0 and y1 >= y0"
            raise ValueError(msg)
        return self

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


class RegionType(StrEnum):
    """DocLayNet classes plus screenshot UI elements."""

    TEXT = "text"
    TITLE = "title"
    SECTION_HEADER = "section_header"
    LIST_ITEM = "list_item"
    TABLE = "table"
    PICTURE = "picture"
    CAPTION = "caption"
    FORMULA = "formula"
    FOOTNOTE = "footnote"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    # Screenshot UI elements
    UI_BUTTON = "ui_button"
    UI_INPUT = "ui_input"
    UI_ICON = "ui_icon"
    UI_IMAGE = "ui_image"
    UI_NAVBAR = "ui_navbar"


class Word(_Model):
    text: str
    bbox: BBox
    conf: Confidence
    script: str | None = Field(default=None, description="ISO 15924 code, e.g. Latn, Deva, Beng.")


class Line(_Model):
    words: list[Word] = Field(default_factory=list)
    bbox: BBox

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


class Region(_Model):
    id: str
    type: RegionType
    bbox: BBox
    conf: Confidence
    model_ver: str | None = None
    lines: list[Line] = Field(default_factory=list)


class Page(_Model):
    index: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    rotation: int = Field(default=0, description="Degrees applied to normalize: 0/90/180/270.")
    regions: list[Region] = Field(default_factory=list)


class TableCell(_Model):
    row: int = Field(ge=0)
    col: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    col_span: int = Field(default=1, ge=1)
    text: str = ""
    bbox: BBox | None = None
    conf: Confidence | None = None


class Table(_Model):
    id: str
    page: int = Field(ge=0)
    bbox: BBox
    cells: list[TableCell] = Field(default_factory=list)


class Entity(_Model):
    """An extracted field with its evidence, e.g. ``total_amount``."""

    field: str
    value: str
    normalized: str | None = None
    conf: Confidence
    evidence: list[str] = Field(default_factory=list, description="Region ids supporting value.")
    grounded: bool | None = Field(
        default=None, description="Set by the grounding verifier; None means not yet verified."
    )


class PIIAction(StrEnum):
    KEEP = "keep"
    REDACT = "redact"


class PIIItem(_Model):
    type: str = Field(description="e.g. EMAIL, PHONE, AADHAAR, PAN, UPI_VPA, CARD.")
    text: str | None = None
    page: int = Field(ge=0)
    bbox: BBox
    conf: Confidence
    action: PIIAction = PIIAction.REDACT


class Forensics(_Model):
    tamper_heatmap_ref: str | None = None
    signals: dict[str, float] = Field(default_factory=dict)
    risk_score: Confidence | None = None


class Classification(_Model):
    label: str
    conf: Confidence
    ood_score: float | None = None


class Quality(_Model):
    score: Confidence | None = None
    blur: float | None = None
    contrast: float | None = None


class Provenance(_Model):
    pipeline_version: str
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    model_ids: dict[str, str] = Field(default_factory=dict)


class Source(_Model):
    filename: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str | None = None
    size_bytes: int = Field(ge=0)


class DarpanDoc(_Model):
    schema_version: str = SCHEMA_VERSION
    source: Source
    pages: list[Page] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    pii: list[PIIItem] = Field(default_factory=list)
    forensics: Forensics | None = None
    classification: Classification | None = None
    quality: Quality | None = None
    provenance: Provenance


def json_schema() -> dict[str, object]:
    """JSON Schema of :class:`DarpanDoc` (draft 2020-12)."""
    return DarpanDoc.model_json_schema()
