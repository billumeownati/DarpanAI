"""Normalized on-disk formats produced by the converters.

- Layout datasets become COCO detection files (``annotations.json`` plus ``images/``).
- KIE datasets become JSON Lines of :class:`KieRecord` (plus ``images/``).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class KieRecord(BaseModel):
    """One document for token-level key information extraction.

    ``boxes`` are ``[x0, y0, x1, y1]`` pixels in the saved image. ``labels`` holds one tag
    per word (source tag set, unchanged); ``fields`` is the document-level parse when the
    source provides one.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    image: str = Field(description="Path relative to the dataset directory.")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    words: list[str]
    boxes: list[list[float]]
    labels: list[str]
    fields: dict[str, object] | None = None

    @model_validator(mode="after")
    def _aligned(self) -> KieRecord:
        if not len(self.words) == len(self.boxes) == len(self.labels):
            msg = "words, boxes and labels must have equal length"
            raise ValueError(msg)
        return self


DOCLAYNET_CATEGORIES: tuple[str, ...] = (
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
)
"""DocLayNet class names; COCO category ids are 1-based positions in this tuple."""
