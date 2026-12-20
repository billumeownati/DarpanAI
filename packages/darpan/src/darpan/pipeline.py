"""The baseline pipeline: ingest, OCR, (layout), assemble, rule-based KIE.

Engines load lazily and are reused across calls, so create one :class:`BaselinePipeline`
and parse many files with it.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from darpan.assemble import AssembleStage
from darpan.ingest import IngestStage, load_bytes
from darpan.kie import ReceiptKieStage
from darpan.layout import HeronLayoutEngine, LayoutStage
from darpan.ocr import OcrStage, RapidOcrEngine
from darpan.schema import DarpanDoc
from darpan.stage import Pipeline, Stage, StageContext


class BaselinePipeline:
    def __init__(
        self,
        layout: bool = True,
        ocr_engine: RapidOcrEngine | None = None,
        layout_engine: HeronLayoutEngine | None = None,
    ) -> None:
        analysis: list[Stage[Any, Any]] = [OcrStage(ocr_engine)]
        if layout:
            analysis.append(LayoutStage(layout_engine))
        analysis += [AssembleStage(), ReceiptKieStage()]
        self._ingest = IngestStage()
        self._analysis = Pipeline(analysis)

    def parse_path(self, path: Path) -> DarpanDoc:
        return self.parse_bytes(path.read_bytes(), path.name)

    def parse_bytes(self, data: bytes, filename: str) -> DarpanDoc:
        ctx = StageContext()
        start = time.perf_counter()
        loaded = load_bytes(data, filename, self._ingest.max_pages, self._ingest.dpi)
        ctx.timings_ms[self._ingest.name] = (time.perf_counter() - start) * 1000.0
        doc, ctx = self._analysis.run(loaded, ctx)
        assert isinstance(doc, DarpanDoc)
        doc.provenance.stage_timings_ms = dict(ctx.timings_ms)
        return doc
