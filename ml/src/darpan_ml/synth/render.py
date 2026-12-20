"""Render HTML to a PNG and read exact word/region boxes from the DOM.

Templates mark layout blocks with ``data-region`` (+ ``data-type`` and optional
``data-field`` / ``data-norm``) and wrap every word in ``<span class="w">`` (see the ``words``
Jinja filter). The browser then gives pixel-exact boxes, so labels need no annotation.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Self

from markupsafe import Markup
from playwright.sync_api import Browser, Playwright, sync_playwright

from darpan.schema import (
    BBox,
    DarpanDoc,
    Entity,
    Line,
    Page,
    Provenance,
    Region,
    RegionType,
    Source,
    Word,
)

GENERATOR = "darpan-synth@0.1.0"

_COLLECT_JS = """
async () => {
  await document.fonts.ready;
  const root = document.querySelector('#page');
  const o = root.getBoundingClientRect();
  const box = (el) => {
    const r = el.getBoundingClientRect();
    return [r.left - o.left, r.top - o.top, r.right - o.left, r.bottom - o.top];
  };
  const regions = [...root.querySelectorAll('[data-region]')].map((el) => ({
    id: el.dataset.region, type: el.dataset.type || 'text',
    field: el.dataset.field || null, norm: el.dataset.norm || null, bbox: box(el),
  }));
  const words = [...root.querySelectorAll('.w')].map((el) => {
    const reg = el.closest('[data-region]');
    return {text: el.textContent, bbox: box(el), region: reg ? reg.dataset.region : null};
  });
  return {width: o.width, height: o.height, regions, words};
}
"""


def words_filter(text: str) -> Markup:
    """Jinja filter: wrap each whitespace-separated word in ``<span class="w">``."""
    return Markup(" ").join(Markup('<span class="w">{}</span>').format(w) for w in text.split())


@dataclass
class Capture:
    png: bytes
    dom: dict[str, Any]


class Renderer:
    """Reusable headless Chromium. Use as a context manager."""

    def __init__(self) -> None:
        self._pw: Playwright | None = None
        self._browser: Browser | None = None

    def __enter__(self) -> Self:
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def render(self, html: str, width: int) -> Capture:
        assert self._browser, "use Renderer as a context manager"
        page = self._browser.new_page(viewport={"width": width, "height": 800})
        try:
            page.set_content(html, wait_until="load")
            dom = page.evaluate(_COLLECT_JS)
            png = page.screenshot(
                clip={"x": 0, "y": 0, "width": dom["width"], "height": dom["height"]},
                full_page=True,
            )
        finally:
            page.close()
        return Capture(png=png, dom=dom)


def _group_lines(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Cluster words into visual lines: a word starts a new line when its vertical centre
    falls below the bottom of the current line."""
    lines: list[list[dict[str, Any]]] = []
    bottoms: list[float] = []
    for w in sorted(words, key=lambda w: ((w["bbox"][1] + w["bbox"][3]) / 2, w["bbox"][0])):
        cy = (w["bbox"][1] + w["bbox"][3]) / 2
        if lines and cy <= bottoms[-1]:
            lines[-1].append(w)
            bottoms[-1] = max(bottoms[-1], w["bbox"][3])
        else:
            lines.append([w])
            bottoms.append(w["bbox"][3])
    return [sorted(line, key=lambda w: w["bbox"][0]) for line in lines]


def _bbox(b: list[float]) -> BBox:
    return BBox(x0=b[0], y0=b[1], x1=b[2], y1=b[3])


def build_doc(
    capture: Capture, filename: str, template: str, seed: int, locale: str = "en"
) -> DarpanDoc:
    """Assemble DarpanDoc ground truth from a rendered capture."""
    dom = capture.dom
    by_region: dict[str | None, list[dict[str, Any]]] = {}
    for w in dom["words"]:
        by_region.setdefault(w["region"], []).append(w)

    regions: list[Region] = []
    entities: list[Entity] = []
    for r in dom["regions"]:
        lines = [
            Line(
                words=[
                    Word(text=w["text"], bbox=_bbox(w["bbox"]), conf=1.0, script="Latn")
                    for w in line
                ],
                bbox=_bbox(
                    [
                        min(w["bbox"][0] for w in line),
                        min(w["bbox"][1] for w in line),
                        max(w["bbox"][2] for w in line),
                        max(w["bbox"][3] for w in line),
                    ]
                ),
            )
            for line in _group_lines(by_region.get(r["id"], []))
        ]
        regions.append(
            Region(
                id=r["id"],
                type=RegionType(r["type"]),
                bbox=_bbox(r["bbox"]),
                conf=1.0,
                model_ver=GENERATOR,
                lines=lines,
            )
        )
        if r["field"]:
            value = " ".join(line.text for line in lines)
            entities.append(
                Entity(
                    field=r["field"],
                    value=value,
                    normalized=r["norm"],
                    conf=1.0,
                    evidence=[r["id"]],
                    grounded=True,
                )
            )

    return DarpanDoc(
        source=Source(
            filename=filename,
            sha256=hashlib.sha256(capture.png).hexdigest(),
            media_type="image/png",
            size_bytes=len(capture.png),
        ),
        pages=[
            Page(
                index=0,
                width=math.ceil(dom["width"]),
                height=math.ceil(dom["height"]),
                regions=regions,
            )
        ],
        entities=entities,
        provenance=Provenance(
            pipeline_version=GENERATOR,
            model_ids={"template": template, "seed": str(seed), "locale": locale},
        ),
    )
