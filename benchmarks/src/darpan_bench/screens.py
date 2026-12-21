"""A small real-screenshot test set for the router's screenshot classes.

The router's screenshot classes are trained on synthetic pages, so held-out synthetic accuracy
says little about real screens. ``capture`` renders public pages and web apps listed in
``benchmarks/screens_sources.yaml`` with headless Chromium; ``evaluate`` runs the router on the
captured images. The images stay on disk (``data/real-screens``, git-ignored): only the source
list, with each source's license note, is versioned. Nothing here is training data.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from darpan.onnx_classifier import OnnxImageClassifier
from darpan.router import RouterEngine
from darpan.taxonomy import CLASSES

MOBILE_UA = (
    "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Mobile Safari/537.36"
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class Source:
    label: str
    url: str
    license: str
    viewport: tuple[int, int] = (1280, 800)
    mobile: bool = False
    expect_error: bool = False  # a browser error page is the screenshot
    wait_ms: int = 2500
    note: str = ""

    @property
    def slug(self) -> str:
        text = re.sub(r"^https?://", "", self.url)
        return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:70] or "page"


def load_sources(path: Path) -> list[Source]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sources: list[Source] = []
    for group in raw["groups"]:
        for entry in group["urls"]:
            item = entry if isinstance(entry, dict) else {"url": entry}
            vp = item.get("viewport", group.get("viewport", [1280, 800]))
            sources.append(
                Source(
                    label=group["label"],
                    url=item["url"],
                    license=item.get("license", group["license"]),
                    viewport=(int(vp[0]), int(vp[1])),
                    mobile=bool(group.get("mobile", False)),
                    expect_error=bool(group.get("expect_error", False)),
                    wait_ms=int(item.get("wait_ms", group.get("wait_ms", 2500))),
                    note=item.get("note", ""),
                )
            )
    unknown = {s.label for s in sources} - set(CLASSES)
    if unknown:
        raise ValueError(f"labels not in the taxonomy: {sorted(unknown)}")
    return sources


def _looks_blank(image: Image.Image) -> bool:
    """Almost every pixel has the page's background value (error pages are mostly white)."""
    arr = np.asarray(image.convert("L"))
    background = np.bincount(arr.ravel(), minlength=256).argmax()
    return float((np.abs(arr.astype(np.int16) - background) > 8).mean()) < 0.0005


def capture(
    sources: list[Source],
    out: Path,
    timeout_ms: int = 25_000,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Screenshot every source (first viewport only, like a user's screenshot)."""
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for src in sources:
            target = out / src.label / f"{src.slug}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            context = browser.new_context(
                viewport={"width": src.viewport[0], "height": src.viewport[1]},
                is_mobile=src.mobile,
                has_touch=src.mobile,
                user_agent=MOBILE_UA if src.mobile else None,
                device_scale_factor=2 if src.mobile else 1,
                locale="en-US",
            )
            page = context.new_page()
            status: int | None = None
            error = ""
            try:
                response = page.goto(src.url, timeout=timeout_ms, wait_until="load")
                status = response.status if response else None
            except PlaywrightError as exc:
                error = str(exc).splitlines()[0][:120]
            try:
                if error and not src.expect_error:
                    raise RuntimeError(error)
                page.wait_for_timeout(src.wait_ms)
                page.screenshot(path=str(target), timeout=timeout_ms)
                image = Image.open(target).convert("RGB")
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                if _looks_blank(image) or digest in seen:
                    target.unlink()
                    raise RuntimeError("blank or duplicate screenshot")
                seen.add(digest)
                records.append(
                    {
                        "label": src.label,
                        "file": f"{src.label}/{target.name}",
                        "url": src.url,
                        "license": src.license,
                        "http_status": status,
                        "browser_error": error,
                        "viewport": list(src.viewport),
                        "mobile": src.mobile,
                        "captured": datetime.now(UTC).strftime("%Y-%m-%d"),
                    }
                )
                log(f"  ok    {src.label:18} {src.url}")
            except Exception as exc:  # one bad page must not stop the run
                log(f"  skip  {src.label:18} {src.url}  ({str(exc).splitlines()[0][:80]})")
            finally:
                context.close()
        browser.close()
    manifest = out / "manifest.json"
    if manifest.exists():  # a partial run keeps the other classes' records
        ran = {src.label for src in sources}
        old = json.loads(manifest.read_text(encoding="utf-8"))
        records = [r for r in old if r["label"] not in ran] + records
    manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8", newline="\n")
    return records


def load_images(root: Path) -> list[tuple[str, Path]]:
    """``(label, path)`` for ``root/<class>/*.png``."""
    items: list[tuple[str, Path]] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if folder.name not in CLASSES:
            continue
        items += [
            (folder.name, f) for f in sorted(folder.iterdir()) if f.suffix.lower() in IMAGE_SUFFIXES
        ]
    return items


def evaluate(root: Path, model: Path) -> dict[str, Any]:
    """Router accuracy on real screenshots: with the OOD gate (as served) and raw top-1."""
    classifier = OnnxImageClassifier(model)
    router = RouterEngine(classifier)
    items = load_images(root)
    labels = [label for label, _ in items]
    gated: list[str] = []
    raw: list[str] = []
    start = time.perf_counter()
    for _, path in items:
        image = Image.open(path).convert("RGB")
        gated.append(router.classify(image).label)
        raw.append(classifier.meta.labels[int(np.argmax(classifier.logits([image])[0]))])
    seconds = time.perf_counter() - start
    per_class: dict[str, dict[str, Any]] = {}
    for label in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == label]
        per_class[label] = {
            "n": len(idx),
            "recall": sum(raw[i] == label for i in idx) / len(idx),
            "recall_gated": sum(gated[i] == label for i in idx) / len(idx),
            "predicted": dict(Counter(raw[i] for i in idx).most_common(4)),
            "rejected_as_unknown": sum(gated[i] == "unknown" for i in idx) / len(idx),
        }
    n = len(items)
    return {
        "model": model.name,
        "input_size": classifier.meta.size,
        "n": n,
        "accuracy": sum(r == y for r, y in zip(raw, labels, strict=True)) / n,
        "accuracy_gated": sum(g == y for g, y in zip(gated, labels, strict=True)) / n,
        "macro_recall": float(np.mean([c["recall"] for c in per_class.values()])),
        "per_class": per_class,
        "seconds_per_image": seconds / n,
    }
