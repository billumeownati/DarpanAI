"""Training screenshots from open datasets (router classes that real screens need).

The sources are sampled shards of public datasets that carry open licenses (see the dataset
registry), downloaded to ``data/external`` by hand. This module maps each source's own labels
(app names, window titles) onto router classes and writes downsized PNGs to
``<out>/<class>/<source>-<id>.png`` plus a ``manifest.json`` with provenance. Screens whose app
does not match a taxonomy class are skipped rather than guessed. The real-screenshot test set
(``darpan-bench screens``) is never mixed in: it stays test-only.

DeskForge-1M is supported but not used by default: its scenes are busy multi-window desktops, so
the largest window's app is a weak label for a whole screenshot (see docs/data.md).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LONG_SIDE = 1024

# OSWorld-Auth primary app -> router class. Writer, Impress, GIMP and Thunderbird have no class.
OSWORLD_CLASS = {"libreoffice_calc": "spreadsheet", "vs_code": "code_ide", "chrome": "web_page"}
CODE_SUFFIXES = (
    ".py",
    ".js",
    ".ts",
    ".html",
    ".css",
    ".c",
    ".cpp",
    ".h",
    ".java",
    ".go",
    ".rs",
    ".json",
    ".sh",
    ".php",
    ".rb",
    ".yaml",
    ".yml",
    ".xml",
    ".sql",
)
PANELS = ("Panel", "plank", "Xfwm4", "Desktop")
MIN_WINDOW_SHARE = 0.35  # the labelled app must fill this share of the screen


def is_blank(image: Image.Image) -> bool:
    """Nearly every pixel has the background value (an empty window or a loading screen)."""
    gray = np.asarray(image.convert("L"))
    background = np.bincount(gray.ravel(), minlength=256).argmax()
    return float((np.abs(gray.astype(np.int16) - background) > 8).mean()) < 0.002


def shrink(src: Path, dst: Path, long_side: int = LONG_SIDE) -> tuple[int, int] | None:
    """Downsized copy of ``src`` at ``dst``; ``None`` (nothing written) for a blank screen."""
    image = Image.open(src).convert("RGB")
    if is_blank(image):
        return None
    scale = long_side / max(image.size)
    if scale < 1.0:
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    image.save(dst)
    return image.size


def deskforge_class(record: dict[str, Any]) -> str | None:
    """Class of a DeskForge desktop scene from its largest application window."""
    windows = [
        w
        for w in record["window_stack"]
        if not any(p in w["name"] for p in PANELS) and w["rect"]["w"] < record["width"]
    ]
    if not windows:
        return None
    biggest = max(windows, key=lambda w: w["rect"]["w"] * w["rect"]["h"])
    share = biggest["rect"]["w"] * biggest["rect"]["h"] / (record["width"] * record["height"])
    if share < MIN_WINDOW_SHARE:  # a busy desktop is not a picture of one application
        return None
    top = biggest["name"]
    lowered = top.lower()
    if "chromium" in lowered:
        return "web_page"
    if "visual studio code" in lowered or "bluefish" in lowered:
        return "code_ide"
    if any(t in lowered for t in ("mousepad", "gedit", "text editor")):
        stem = top.split(" - ")[0].rstrip(")").lower()
        return "code_ide" if stem.endswith(CODE_SUFFIXES) else None
    if "system monitor" in lowered:
        return "dashboard_chart"
    return None


def from_deskforge(shard_dir: Path, out: Path, cap: int, seed: int = 0) -> list[dict[str, Any]]:
    """One frame per scene, at most ``cap`` per class."""
    records = sorted(shard_dir.glob("*.record.json"))
    random.Random(seed).shuffle(records)
    taken: dict[str, int] = {}
    seen_scenes: set[str] = set()
    out_records: list[dict[str, Any]] = []
    for path in records:
        record = json.loads(path.read_text(encoding="utf-8"))
        label = deskforge_class(record)
        scene = record["scene_id"]
        png = path.with_name(path.name.replace(".record.json", ".png"))
        if label is None or scene in seen_scenes or taken.get(label, 0) >= cap or not png.exists():
            continue
        name = f"deskforge-{record['observation_key'].split('__')[-1]}.png"
        size = shrink(png, out / label / name)
        if size is None:
            continue
        seen_scenes.add(scene)
        taken[label] = taken.get(label, 0) + 1
        w, h = size
        out_records.append(
            _row("DeskForge-1M", "MIT", label, f"{label}/{name}", record["observation_key"], w, h)
        )
    return out_records


def from_osworld(
    roots: Iterable[Path], out: Path, per_trajectory: int, cap: int, seed: int = 0
) -> list[dict[str, Any]]:
    """A few evenly spaced frames per trajectory of a mapped app, at most ``cap`` per class."""
    rng = random.Random(seed)
    tasks = sorted(t for root in roots for t in root.rglob("task.json"))
    rng.shuffle(tasks)
    taken: dict[str, int] = {}
    out_records: list[dict[str, Any]] = []
    for task in tasks:
        label = OSWORLD_CLASS.get(json.loads(task.read_text(encoding="utf-8")).get("app", ""))
        frames = sorted((task.parent / "observations").glob("*.png"))
        if label is None or not frames:
            continue
        step = max(1, len(frames) // per_trajectory)
        for png in frames[::step][:per_trajectory]:
            if taken.get(label, 0) >= cap:
                break
            name = f"osworld-{task.parent.name}-{png.stem}.png"
            size = shrink(png, out / label / name)
            if size is None:
                continue
            taken[label] = taken.get(label, 0) + 1
            w, h = size
            out_records.append(
                _row(
                    "OSWorld-Auth",
                    "CC-BY-4.0",
                    label,
                    f"{label}/{name}",
                    f"{task.parent.name}/{png.name}",
                    w,
                    h,
                )
            )
    return out_records


def from_odyssey(root: Path, out: Path, cap: int) -> list[dict[str, Any]]:
    """GUI-Odyssey Android screenshots: every one is a mobile app screen."""
    sample = json.loads((root / "sample.json").read_text(encoding="utf-8"))
    out_records: list[dict[str, Any]] = []
    for item in sample[:cap]:
        name = f"odyssey-{Path(item['file']).stem}.png"
        size = shrink(root / item["file"], out / "mobile_app" / name)
        if size is None:
            continue
        w, h = size
        out_records.append(
            _row("GUI-Odyssey", "CC-BY-4.0", "mobile_app", f"mobile_app/{name}", item["file"], w, h)
        )
    return out_records


def _row(
    source: str, license_: str, label: str, file: str, origin: str, w: int, h: int
) -> dict[str, Any]:
    return {
        "source": source,
        "license": license_,
        "label": label,
        "file": file,
        "origin": origin,
        "size": [w, h],
    }


def build(
    out: Path,
    odyssey: Path | None,
    osworld: list[Path],
    deskforge: Path | None,
    cap: int = 300,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if odyssey:
        records += from_odyssey(odyssey, out, cap)
    if osworld:
        records += from_osworld(osworld, out, per_trajectory=4, cap=cap)
    if deskforge:
        records += from_deskforge(deskforge, out, cap)
    counts: dict[str, int] = {}
    for r in records:
        key = f"{r['label']} ({r['source']})"
        counts[key] = counts.get(key, 0) + 1
    log(f"wrote {len(records)} screens: {counts}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(records, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return records
