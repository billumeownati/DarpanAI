"""Assemble stage: merge OCR lines and detected layout regions into a DarpanDoc.

Baseline behaviour (the reference that learned components must beat):

- each OCR line goes to the smallest detected region that contains the line's centre;
- lines outside every region become their own ``text`` region (so with no layout model,
  every line is a region);
- reading order is the raw top-to-bottom, left-to-right sort of region boxes.
"""

from __future__ import annotations

from darpan import __version__
from darpan.schema import BBox, DarpanDoc, Line, Page, Provenance, Region, RegionType
from darpan.stage import StageContext
from darpan.types import AnalyzedDocument, DetectedRegion, OcrLine

OCR_ONLY = "ocr-only"


def _centre(box: BBox) -> tuple[float, float]:
    return (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2


def _area(box: BBox) -> float:
    return box.width * box.height


def _contains(box: BBox, x: float, y: float) -> bool:
    return box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1


def _to_line(line: OcrLine) -> Line:
    return Line(words=line.words, bbox=line.bbox)


def _assign(
    lines: list[OcrLine], detected: list[DetectedRegion]
) -> tuple[list[list[OcrLine]], list[OcrLine]]:
    buckets: list[list[OcrLine]] = [[] for _ in detected]
    orphans: list[OcrLine] = []
    for line in lines:
        x, y = _centre(line.bbox)
        hits = [i for i, r in enumerate(detected) if _contains(r.bbox, x, y)]
        if hits:
            buckets[min(hits, key=lambda i: _area(detected[i].bbox))].append(line)
        else:
            orphans.append(line)
    return buckets, orphans


class AssembleStage:
    name = "assemble"
    version = "1"

    def run(self, inp: AnalyzedDocument, ctx: StageContext) -> DarpanDoc:
        pages: list[Page] = []
        for index, image in enumerate(inp.pages):
            detected = inp.regions[index] if inp.regions is not None else []
            buckets, orphans = _assign(inp.lines[index], detected)
            layout_id = inp.model_ids.get("layout")

            drafts: list[tuple[RegionType, BBox, float, str | None, list[OcrLine]]] = [
                (
                    r.type,
                    r.bbox,
                    r.conf,
                    layout_id,
                    sorted(b, key=lambda ln: (ln.bbox.y0, ln.bbox.x0)),
                )
                for r, b in zip(detected, buckets, strict=True)
            ]
            drafts += [(RegionType.TEXT, ln.bbox, ln.conf, OCR_ONLY, [ln]) for ln in orphans]
            drafts.sort(key=lambda d: (d[1].y0, d[1].x0))

            regions = [
                Region(
                    id=f"p{index}-r{k}",
                    type=rtype,
                    bbox=bbox,
                    conf=conf,
                    model_ver=model,
                    lines=[_to_line(ln) for ln in lines],
                )
                for k, (rtype, bbox, conf, model, lines) in enumerate(drafts)
            ]
            rotation = inp.rotations[index] if index < len(inp.rotations) else 0
            pages.append(
                Page(
                    index=index,
                    width=image.width,
                    height=image.height,
                    rotation=rotation,
                    regions=regions,
                )
            )

        return DarpanDoc(
            source=inp.source,
            pages=pages,
            quality=inp.quality,
            classification=inp.classification,
            provenance=Provenance(pipeline_version=__version__, model_ids=dict(inp.model_ids)),
        )
