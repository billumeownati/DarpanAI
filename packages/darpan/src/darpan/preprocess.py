"""Preprocess stage: orientation correction, quality scoring and routing, before OCR."""

from __future__ import annotations

import time

from darpan.orient import OrientationEngine, upright
from darpan.quality import QualityEngine, heuristic_quality
from darpan.router import RouterEngine
from darpan.schema import Quality
from darpan.stage import StageContext
from darpan.types import LoadedDocument


class PreprocessStage:
    """Every part is optional: with no engines it only records the heuristic quality."""

    name = "preprocess"
    version = "1"

    def __init__(
        self,
        orientation: OrientationEngine | None = None,
        router: RouterEngine | None = None,
        quality: bool | QualityEngine = True,
    ) -> None:
        self.orientation = orientation
        self.router = router
        self.quality = quality

    def run(self, inp: LoadedDocument, ctx: StageContext) -> LoadedDocument:
        timings: dict[str, float] = {}

        if self.orientation is not None:
            start = time.perf_counter()
            ks = [self.orientation.correction(page)[0] for page in inp.pages]
            inp.pages = [upright(p, k) for p, k in zip(inp.pages, ks, strict=True)]
            inp.rotations = [90 * k for k in ks]
            ctx.model_ids["orientation"] = self.orientation.model_id
            timings["orientation"] = (time.perf_counter() - start) * 1000.0

        if self.quality:
            start = time.perf_counter()
            engine = self.quality if isinstance(self.quality, QualityEngine) else None
            per_page = [engine.quality(p) if engine else heuristic_quality(p) for p in inp.pages]
            if engine is not None:
                ctx.model_ids["quality"] = engine.model_id
            inp.quality = Quality(
                score=sum(q.score or 0.0 for q in per_page) / len(per_page),
                blur=min(q.blur or 0.0 for q in per_page),
                contrast=min(q.contrast or 0.0 for q in per_page),
            )
            timings["quality"] = (time.perf_counter() - start) * 1000.0

        if self.router is not None:
            start = time.perf_counter()
            inp.classification = self.router.classify(inp.pages[0])
            ctx.model_ids["router"] = self.router.model_id
            timings["router"] = (time.perf_counter() - start) * 1000.0

        for key, value in timings.items():
            ctx.timings_ms[f"preprocess.{key}"] = value
        return inp
