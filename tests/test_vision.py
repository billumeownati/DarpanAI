from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from darpan.onnx_classifier import ClassifierMeta, OnnxImageClassifier
from darpan.orient import OrientationEngine, rotate_cw
from darpan.preprocess import PreprocessStage
from darpan.router import RouterEngine
from darpan.schema import (
    Classification,
    DarpanDoc,
    Line,
    Page,
    Provenance,
    Region,
    RegionType,
    Source,
    Word,
)
from darpan.stage import StageContext
from darpan.taxonomy import CLASSES, UNKNOWN
from darpan.types import LoadedDocument
from darpan_ml.vision.degrade import DEGRADATIONS, apply, degrade
from darpan_ml.vision.sources import list_images, load_split, split_of


class FakeClassifier:
    """Stands in for OnnxImageClassifier: returns fixed logits."""

    model_id = "fake@0"

    def __init__(self, logits: list[float], meta: ClassifierMeta) -> None:
        self._logits = np.asarray([logits], dtype=np.float64)
        self.meta = meta

    def logits(self, images: object) -> np.ndarray:
        return self._logits


def source() -> Source:
    return Source(filename="x", sha256="a" * 64, size_bytes=1)


def loaded(images: list[Image.Image]) -> LoadedDocument:
    return LoadedDocument(source=source(), pages=images)


def test_orientation_engine_corrects_when_confident() -> None:
    meta = ClassifierMeta(labels=["0", "90", "180", "270"])
    sure = OrientationEngine(FakeClassifier([0, 0, 12, 0], meta))  # type: ignore[arg-type]
    unsure = OrientationEngine(FakeClassifier([0.1, 0, 0.2, 0], meta))  # type: ignore[arg-type]
    page = Image.new("RGB", (40, 20), "white")
    assert sure.correction(page)[0] == 2
    assert unsure.correction(page)[0] == 0  # low confidence: leave the page alone


def test_preprocess_stage_rotates_pages_and_records_everything() -> None:
    meta = ClassifierMeta(labels=["0", "90", "180", "270"])
    engine = OrientationEngine(FakeClassifier([0, 12, 0, 0], meta))  # type: ignore[arg-type]
    page = Image.new("RGB", (40, 20), "white")
    ctx = StageContext()
    out = PreprocessStage(orientation=engine).run(loaded([rotate_cw(page, 1)]), ctx)
    assert out.pages[0].size == (40, 20)  # rotated back to landscape
    assert out.rotations == [90]
    assert out.quality is not None
    assert ctx.model_ids["orientation"] == "fake@0"
    assert {"preprocess.orientation", "preprocess.quality"} <= set(ctx.timings_ms)


def test_router_rejects_out_of_distribution_inputs() -> None:
    logits = [0.0] * len(CLASSES)
    logits[CLASSES.index("chat")] = 9.0
    meta = ClassifierMeta(labels=list(CLASSES), ood_threshold=-5.0)
    engine = RouterEngine(FakeClassifier(logits, meta))  # type: ignore[arg-type]
    result = engine.classify(Image.new("RGB", (10, 10)))
    assert result.label == "chat"  # energy is about -9, below the threshold of -5
    flat = RouterEngine(FakeClassifier([0.0] * len(CLASSES), meta))  # type: ignore[arg-type]
    rejected = flat.classify(Image.new("RGB", (10, 10)))
    assert rejected.label == UNKNOWN
    assert rejected.ood_score is not None


def test_receipt_rules_follow_the_router() -> None:
    from darpan.kie import ReceiptKieStage

    box_args = {"x0": 0.0, "y0": 0.0, "x1": 100.0, "y1": 20.0}
    from darpan.schema import BBox

    box = BBox(**box_args)
    line = Line(words=[Word(text="TOTAL 9.99", bbox=box, conf=0.9)], bbox=box)
    region = Region(id="r0", type=RegionType.TEXT, bbox=box, conf=1.0, lines=[line])

    def doc(label: str | None) -> DarpanDoc:
        return DarpanDoc(
            source=source(),
            pages=[Page(index=0, width=100, height=100, regions=[region])],
            classification=Classification(label=label, conf=0.9) if label else None,
            provenance=Provenance(pipeline_version="t"),
        )

    def fields(label: str | None) -> set[str]:
        return {e.field for e in ReceiptKieStage().run(doc(label), StageContext()).entities}

    assert "total" in fields(None)  # no router: baseline behaviour
    assert "total" in fields("receipt")
    assert fields("chat") == set()
    assert fields(UNKNOWN) == set()


# ------------------------------------------------------------------ degradations, sources


def noisy_page() -> Image.Image:
    rng = np.random.default_rng(1)
    return Image.fromarray(rng.integers(0, 255, (400, 600, 3), dtype=np.uint8))


@pytest.mark.parametrize("name", list(DEGRADATIONS))
def test_degradations_keep_size_and_get_worse_with_severity(name: str) -> None:
    page = noisy_page()
    mild, harsh = apply(page, name, 0.1), apply(page, name, 0.9)
    assert mild.size == harsh.size == page.size

    def diff(img: Image.Image) -> float:
        return float(np.abs(np.asarray(img, np.float32) - np.asarray(page, np.float32)).mean())

    assert diff(harsh) > diff(mild)


def test_degrade_label_is_one_minus_max_severity_and_deterministic() -> None:
    page = noisy_page()
    a, qa, names_a = degrade(page, np.random.default_rng(7))
    b, qb, names_b = degrade(page, np.random.default_rng(7))
    assert qa == qb
    assert names_a == names_b
    assert 0.0 <= qa <= 1.0
    assert np.array_equal(np.asarray(a), np.asarray(b))
    clean = [degrade(page, np.random.default_rng(s), max_ops=0) for s in range(3)]
    assert all(q == 1.0 and not names for _, q, names in clean)


def test_split_is_stable_and_roughly_proportional() -> None:
    assert split_of("a/b.png") == split_of("a/b.png")
    splits = [split_of(f"src/{i}.png") for i in range(2000)]
    assert 0.15 < splits.count("test") / 2000 < 0.25
    assert 0.05 < splits.count("val") / 2000 < 0.15


def make_pages(root: Path, n: int = 30) -> Path:
    folder = root / "images"
    folder.mkdir(parents=True)
    for i in range(n):
        img = Image.new("RGB", (160, 100), "white")
        ImageDraw.Draw(img).text((8, 8 + (i % 5) * 10), f"Hello page {i}", fill="black")
        img.save(folder / f"p{i:03d}.png")
    return root


def test_every_page_lands_in_exactly_one_split(tmp_path: Path) -> None:
    root = make_pages(tmp_path / "toy")
    total = len(list_images([root]))
    sizes = [len(load_split([root], s)) for s in ("train", "val", "test")]
    assert total == 30
    assert sum(sizes) == total
    assert sizes[0] > sizes[1]


# ----------------------------------------------------------- tiny train -> export -> serve


@pytest.mark.slow
def test_orientation_train_export_and_serve(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from darpan_ml.vision.train import train_orientation

    root = make_pages(tmp_path / "toy", n=60)
    out = tmp_path / "models"
    result = train_orientation(
        [root], out, epochs=1, pretrained=False, batch_size=16, device="cpu", log=lambda _: None
    )
    assert result.model_path.exists()
    assert result.model_path.with_suffix(".json").exists()
    assert result.metrics["onnx_max_abs_diff"] < 1e-3  # ONNX Runtime matches PyTorch
    assert 0.0 <= result.metrics["accuracy"] <= 1.0

    engine = OrientationEngine(OnnxImageClassifier(result.model_path))
    k, conf = engine.predict(Image.new("RGB", (160, 100), "white"))
    assert k in range(4)
    assert 0.25 <= conf <= 1.0


def test_subsample_is_stable_and_spread() -> None:
    from darpan_ml.vision.sources import subsample

    paths = [Path(f"class/{i:04d}.png") for i in range(100)]
    a, b = subsample(paths, 10), subsample(list(reversed(paths)), 10)
    assert a == b  # independent of input order
    assert len(a) == 10
    assert max(int(p.stem) for p in a) > 50  # not just the first ten in sorted order
    assert subsample(paths, None) is paths
    assert subsample(paths, 500) is paths


def test_per_root_cap_and_tiff_support(tmp_path: Path) -> None:
    root = tmp_path / "scans"
    root.mkdir()
    for i in range(40):
        Image.new("L", (80, 100), 255).save(root / f"s{i:03d}.tif")
    pages = [len(load_split([root], s, per_root=3)) for s in ("train", "val", "test")]
    assert all(n <= 3 for n in pages)
    assert sum(pages) > 0  # TIFF files are found at all


def test_router_items_use_folder_names_and_per_class_cap(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from darpan_ml.vision.train import class_name, labeled_items

    assert class_name("Scientific Report") == class_name("scientific-report") == "scientific_report"
    root = tmp_path / "docs"
    for folder in ("scientific report", "memo", "not a class"):
        (root / folder).mkdir(parents=True)
        for i in range(30):
            Image.new("RGB", (60, 80), "white").save(root / folder / f"{i:03d}.png")
    items = labeled_items([root], "train", per_class=2)
    from darpan.taxonomy import CLASS_TO_ID

    assert {label for label, _ in items} <= {CLASS_TO_ID["scientific_report"], CLASS_TO_ID["memo"]}
    assert len(items) <= 4


def test_synth_folders_map_to_router_classes() -> None:
    pytest.importorskip("torch")
    from darpan_ml.vision.sources import SCREEN_SOURCES
    from darpan_ml.vision.train import source_label

    assert source_label("synth-chat") == "chat"
    assert source_label("synth-web_page") == "web_page"
    assert source_label("cord") == "receipt"
    assert source_label("funsd") is None
    assert source_label("synth-not_a_class") is None
    # every screenshot class except chat has a generated folder
    labels = {source_label(name) for name in SCREEN_SOURCES if name.startswith("synth-")}
    from darpan.taxonomy import SCREENSHOT_CLASSES

    assert labels == set(SCREENSHOT_CLASSES) - {"chat"}


def test_router_trains_at_a_custom_input_size(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from darpan_ml.vision.train import train_router

    for name in ("invoice", "letter"):
        folder = tmp_path / "toy" / name
        folder.mkdir(parents=True)
        for i in range(12):
            Image.new("RGB", (90, 120), (i * 10, 40, 40)).save(folder / f"{name}_{i}.png")
    result = train_router(
        [tmp_path / "toy"],
        tmp_path / "out",
        epochs=1,
        batch_size=8,
        pretrained=False,
        device="cpu",
        size=96,
        log=lambda _: None,
    )
    assert result.metrics["input_size"] == 96
    clf = OnnxImageClassifier(result.model_path)
    assert clf.meta.size == 96
    assert clf.logits([Image.new("RGB", (50, 70), "white")]).shape == (1, len(CLASSES))


def test_cache_router_pages_writes_shrunk_pngs_once(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from darpan_ml.vision.train import cache_router_pages, router_paths

    for name in ("invoice", "letter"):
        folder = tmp_path / "rvl" / name
        folder.mkdir(parents=True)
        for i in range(10):
            Image.new("RGB", (1200, 1600), (i * 20, 90, 90)).save(folder / f"{name}_{i}.tif")
    out = tmp_path / "cache" / "rvl"
    n = cache_router_pages(
        [tmp_path / "rvl"], out, per_class=None, long_side=200, workers=2, log=lambda _: None
    )
    assert n == 20
    cached = sorted(out.rglob("*.png"))
    assert len(cached) == 20
    assert max(Image.open(cached[0]).size) == 200
    assert cache_router_pages([tmp_path / "rvl"], out, None, 200, 2, log=lambda _: None) == 20
    # every page keeps the split of the page it was made from
    for split in ("train", "val", "test"):
        before = router_paths([tmp_path / "rvl"], split)
        after = router_paths([out], split)
        assert {k: sorted(p.name + ".png" for p in v) for k, v in before.items()} == {
            k: sorted(p.name for p in v) for k, v in after.items()
        }
