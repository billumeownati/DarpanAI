import json
from pathlib import Path

from PIL import Image, ImageDraw

from darpan_ml.vision import external


def _page(path: Path, blank: bool = False, size: tuple[int, int] = (1600, 900)) -> None:
    image = Image.new("RGB", size, "white")
    if not blank:
        draw = ImageDraw.Draw(image)
        for i in range(0, size[1], 40):
            draw.rectangle((50, i, size[0] // 2, i + 14), fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _record(name: str, w: int = 3840, h: int = 2160) -> dict[str, object]:
    return {
        "width": w,
        "height": h,
        "scene_id": name,
        "observation_key": f"shard-0__scene-{name}-step00",
        "window_stack": [
            {"name": "Desktop", "rect": {"x": 0, "y": 0, "w": w, "h": h}},
            {"name": "Top Panel", "rect": {"x": 0, "y": 0, "w": w, "h": 60}},
            {"name": name, "rect": {"x": 0, "y": 60, "w": 3000, "h": 1800}},
        ],
    }


def test_deskforge_class_needs_a_dominant_known_window() -> None:
    def label(title: str, w: int = 3000, h: int = 1800) -> str | None:
        record = _record(title)
        record["window_stack"][2]["rect"] = {"x": 0, "y": 0, "w": w, "h": h}  # type: ignore[index]
        return external.deskforge_class(record)

    assert label("main.py - Visual Studio Code") == "code_ide"
    assert label("index.html (~/site) - Bluefish 2.2") == "code_ide"
    assert label("notes.md - Mousepad") is None  # prose in a text editor is not code
    assert label("app.js - Mousepad") == "code_ide"
    assert label("Docs - Chromium") == "web_page"
    assert label("Qalculate!") is None
    assert label("Docs - Chromium", w=900, h=600) is None  # a small window on a busy desktop


def test_blank_screens_are_skipped(tmp_path: Path) -> None:
    _page(tmp_path / "ok.png")
    _page(tmp_path / "blank.png", blank=True)
    assert external.shrink(tmp_path / "blank.png", tmp_path / "out" / "b.png") is None
    assert not (tmp_path / "out" / "b.png").exists()
    size = external.shrink(tmp_path / "ok.png", tmp_path / "out" / "o.png")
    assert size is not None
    assert max(size) == external.LONG_SIDE


def test_osworld_maps_apps_to_classes_and_caps_frames(tmp_path: Path) -> None:
    root = tmp_path / "osworld"
    for task, app in (("t1", "libreoffice_calc"), ("t2", "vs_code"), ("t3", "gimp")):
        folder = root / "train" / "F01" / task
        folder.mkdir(parents=True)
        (folder / "task.json").write_text(json.dumps({"app": app}), encoding="utf-8")
        for i in range(8):
            _page(folder / "observations" / f"{i:04d}.png")
    out = tmp_path / "ext"
    records = external.from_osworld([root], out, per_trajectory=3, cap=100)
    labels = sorted({r["label"] for r in records})
    assert labels == ["code_ide", "spreadsheet"]  # gimp has no class
    assert len([r for r in records if r["label"] == "spreadsheet"]) == 3
    assert all(r["license"] == "CC-BY-4.0" for r in records)
    assert len(list((out / "spreadsheet").glob("*.png"))) == 3


def test_build_writes_a_manifest_with_provenance(tmp_path: Path) -> None:
    root = tmp_path / "odyssey"
    sample = []
    for i in range(4):
        _page(root / "sample" / f"s{i}.png", size=(600, 1300))
        sample.append({"file": f"sample/s{i}.png"})
    (root / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    out = tmp_path / "ext"
    records = external.build(out, root, [], None, cap=3, log=lambda _: None)
    assert len(records) == 3  # capped
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert {r["source"] for r in manifest} == {"GUI-Odyssey"}
    assert all(r["label"] == "mobile_app" for r in manifest)
