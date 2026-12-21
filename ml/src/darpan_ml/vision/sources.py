"""Upright source pages for self-supervised orientation and quality data.

Rotation labels are free only if the source pages are upright. The default sources (FUNSD,
CORD, DocLayNet, darpan-synth) are; add other roots with care. Splits are by file, decided by
a hash of the relative path, so every rotation and degradation of one page lands in one split.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from PIL import Image

DEFAULT_SOURCES = ("funsd", "cord", "doclaynet", "synth-receipt", "synth-chat")
# Screenshot classes: extra router data. Each synth-<class> folder is one class; ext-screens is
# sampled open datasets laid out as <class>/*.png (see vision/external.py).
EXTERNAL_SCREENS = "ext-screens"
SCREEN_SOURCES = (
    EXTERNAL_SCREENS,
    *(
        f"synth-{name}"
        for name in (
            "web_page",
            "mobile_app",
            "code_ide",
            "dashboard_chart",
            "payment_confirmation",
            "dialog_error",
            "spreadsheet",
        )
    ),
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def split_of(key: str, val: float = 0.1, test: float = 0.2) -> str:
    """``train`` / ``val`` / ``test`` from a stable hash of ``key``."""
    u = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if u < test:
        return "test"
    if u < test + val:
        return "val"
    return "train"


def list_images(roots: Iterable[Path]) -> list[tuple[str, Path]]:
    """``(source name, path)`` for every image under each root's ``images`` folder (or root)."""
    found = []
    for root in roots:
        folder = root / "images" if (root / "images").is_dir() else root
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                found.append((root.name, path))
    return found


def subsample(paths: list[Path], n: int | None) -> list[Path]:
    """At most ``n`` paths, chosen by hash of the file name: stable, and spread over the whole
    list rather than the first ``n`` in sorted order."""
    if n is None or len(paths) <= n:
        return paths
    return sorted(paths, key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())[:n]


def load_split(
    roots: Iterable[Path],
    split: str,
    long_side: int = 448,
    limit: int | None = None,
    per_root: int | None = None,
) -> list[tuple[str, Image.Image]]:
    """Images of one split, shrunk so the long side is at most ``long_side`` (kept in memory).

    ``per_root`` caps how many pages each root contributes (for large archives); the cap is
    applied to the split's pages, so it picks a different, stable subset of each split.
    """
    out: list[tuple[str, Image.Image]] = []
    chosen: list[tuple[str, Path]] = []
    by_root: dict[str, list[Path]] = {}
    for source, path in list_images(roots):
        if split_of(f"{source}/{path.name}") == split:
            by_root.setdefault(source, []).append(path)
    for source, paths in by_root.items():
        chosen += [(source, p) for p in subsample(paths, per_root)]
    for source, path in chosen:
        image = Image.open(path).convert("RGB")
        scale = long_side / max(image.size)
        if scale < 1.0:
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        out.append((source, image))
        if limit is not None and len(out) >= limit:
            break
    return out
