"""OCR stage backed by RapidOCR (PP-OCR models on ONNX Runtime, CPU).

RapidOCR returns text lines as quadrilaterals plus, optionally, word-level quadrilaterals.
Both are reduced to axis-aligned boxes, which is exact for horizontal text and a bounding
approximation for rotated text.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image

from darpan.schema import BBox, Word
from darpan.stage import StageContext
from darpan.types import AnalyzedDocument, LoadedDocument, OcrLine


def detect_script(text: str) -> str:
    """ISO 15924 script of ``text``: Deva, Beng, Latn (default) by character ranges."""
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            return "Deva"
        if 0x0980 <= cp <= 0x09FF:
            return "Beng"
    return "Latn"


def quad_to_bbox(quad: Sequence[Sequence[float]]) -> BBox:
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))


def split_words(text: str, bbox: BBox, conf: float) -> list[Word]:
    """Fallback when the engine gives no word boxes: share the line width in proportion to
    each word's character count (spaces count as one character)."""
    tokens = text.split()
    if not tokens:
        return []
    total = sum(len(t) for t in tokens) + len(tokens) - 1
    words: list[Word] = []
    x = bbox.x0
    for token in tokens:
        width = bbox.width * len(token) / total
        words.append(
            Word(
                text=token,
                bbox=BBox(x0=x, y0=bbox.y0, x1=x + width, y1=bbox.y1),
                conf=conf,
                script=detect_script(token),
            )
        )
        x += bbox.width * (len(token) + 1) / total
    return words


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class RapidOcrEngine:
    """Lazy wrapper: the models load on first use."""

    def __init__(self, use_cls: bool = True) -> None:
        self._engine: Any = None
        self.use_cls = use_cls  # RapidOCR's own 180-degree text-line classifier

    @property
    def model_id(self) -> str:
        try:
            version = importlib.metadata.version("rapidocr")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        return f"rapidocr-{version} (PP-OCR, onnxruntime)"

    def read(self, image: Image.Image) -> list[OcrLine]:
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR(
                params={"Global.log_level": "warning", "Global.use_cls": self.use_cls}
            )
        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1]
        out = self._engine(bgr, return_word_box=True)
        if out.txts is None or len(out.txts) == 0:
            return []
        word_results = out.word_results or ()
        lines: list[OcrLine] = []
        for i, text in enumerate(out.txts):
            bbox = quad_to_bbox(out.boxes[i])
            conf = _clip01(out.scores[i])
            raw_words = word_results[i] if i < len(word_results) else ()
            words = [
                Word(
                    text=str(w[0]),
                    bbox=quad_to_bbox(w[2]),
                    conf=_clip01(w[1]),
                    script=detect_script(str(w[0])),
                )
                for w in raw_words
                if str(w[0]).strip()
            ] or split_words(text, bbox, conf)
            lines.append(OcrLine(text=text, bbox=bbox, conf=conf, words=words))
        return lines


class OcrStage:
    name = "ocr"
    version = "1"

    def __init__(self, engine: RapidOcrEngine | None = None) -> None:
        self.engine = engine or RapidOcrEngine()

    def run(self, inp: LoadedDocument, ctx: StageContext) -> AnalyzedDocument:
        ctx.model_ids["ocr"] = self.engine.model_id
        return AnalyzedDocument(
            source=inp.source,
            pages=inp.pages,
            lines=[self.engine.read(page) for page in inp.pages],
            model_ids=dict(ctx.model_ids),
            rotations=inp.rotations,
            quality=inp.quality,
            classification=inp.classification,
        )
