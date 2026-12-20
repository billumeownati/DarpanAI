"""Layout stage backed by ``docling-project/docling-layout-heron`` (RT-DETRv2, Apache-2.0).

Heron predicts the 11 DocLayNet classes plus 6 more. The extra classes that have no
:class:`~darpan.schema.RegionType` (forms, checkboxes, key-value regions, ...) are dropped.
Requires the ``layout`` extra (PyTorch and transformers).
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from darpan.schema import BBox, RegionType
from darpan.stage import StageContext
from darpan.types import AnalyzedDocument, DetectedRegion

HERON_REPO = "docling-project/docling-layout-heron"

LABEL_TO_REGION: dict[str, RegionType] = {
    "caption": RegionType.CAPTION,
    "footnote": RegionType.FOOTNOTE,
    "formula": RegionType.FORMULA,
    "list_item": RegionType.LIST_ITEM,
    "page_footer": RegionType.PAGE_FOOTER,
    "page_header": RegionType.PAGE_HEADER,
    "picture": RegionType.PICTURE,
    "section_header": RegionType.SECTION_HEADER,
    "table": RegionType.TABLE,
    "text": RegionType.TEXT,
    "title": RegionType.TITLE,
    "code": RegionType.TEXT,
}
"""Heron label to DarpanDoc region type. Unlisted labels are ignored."""


class HeronLayoutEngine:
    """Lazy wrapper: weights load on first use."""

    def __init__(self, repo: str = HERON_REPO, threshold: float = 0.3, device: str = "cpu") -> None:
        self.repo = repo
        self.threshold = threshold
        self.device = device
        self._processor: Any = None
        self._model: Any = None

    @property
    def model_id(self) -> str:
        return self.repo

    def _load(self) -> None:
        try:
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
        except ImportError as exc:
            msg = "layout analysis needs the 'layout' extra: pip install 'darpan[layout]'"
            raise ImportError(msg) from exc
        self._processor = AutoImageProcessor.from_pretrained(self.repo)
        self._model = AutoModelForObjectDetection.from_pretrained(self.repo).eval().to(self.device)

    def detect(
        self, image: Image.Image, threshold: float | None = None
    ) -> list[tuple[str, float, BBox]]:
        """Raw detections as ``(heron_label, score, bbox)``, all 17 classes, best first."""
        import torch

        if self._model is None:
            self._load()
        rgb = image.convert("RGB")
        with torch.no_grad():
            inputs = self._processor(images=[rgb], return_tensors="pt").to(self.device)
            outputs = self._model(**inputs)
        result = self._processor.post_process_object_detection(
            outputs,
            target_sizes=[(rgb.height, rgb.width)],
            threshold=self.threshold if threshold is None else threshold,
        )[0]
        detections = []
        for score, label, box in zip(
            result["scores"], result["labels"], result["boxes"], strict=True
        ):
            x0, y0, x1, y1 = (float(v) for v in box)
            bbox = BBox(
                x0=max(0.0, min(x0, x1)),
                y0=max(0.0, min(y0, y1)),
                x1=min(float(rgb.width), max(x0, x1)),
                y1=min(float(rgb.height), max(y0, y1)),
            )
            detections.append((self._model.config.id2label[int(label)], float(score), bbox))
        return sorted(detections, key=lambda d: -d[1])

    def regions(self, image: Image.Image) -> list[DetectedRegion]:
        return [
            DetectedRegion(type=LABEL_TO_REGION[label], bbox=bbox, conf=min(1.0, score))
            for label, score, bbox in self.detect(image)
            if label in LABEL_TO_REGION
        ]


class LayoutStage:
    name = "layout"
    version = "1"

    def __init__(self, engine: HeronLayoutEngine | None = None) -> None:
        self.engine = engine or HeronLayoutEngine()

    def run(self, inp: AnalyzedDocument, ctx: StageContext) -> AnalyzedDocument:
        ctx.model_ids["layout"] = self.engine.model_id
        inp.regions = [self.engine.regions(page) for page in inp.pages]
        inp.model_ids = dict(ctx.model_ids)
        return inp
