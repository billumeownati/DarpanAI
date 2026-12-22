"""Training, calibration and ONNX export for the orientation, quality and router models.

Imports torch and timm, so only the CLI and tests import this module. The same functions run
locally (CPU smoke runs) and on Kaggle (GPU, full data): only the arguments differ.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from darpan.calibration import auroc, ece, energy, fit_temperature, softmax, spearman
from darpan.onnx_classifier import (
    ClassifierMeta,
    OnnxImageClassifier,
    preprocess,
)
from darpan.orient import rotate_cw
from darpan.quality import PATCH, patches
from darpan.taxonomy import CLASS_TO_ID, CLASSES
from darpan_ml.vision.degrade import degrade
from darpan_ml.vision.sources import IMAGE_SUFFIXES, list_images, load_split, split_of, subsample

ORIENT_ARCH = "mobilenetv3_small_100"
ROUTER_ARCH = "efficientnet_b0"


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_tensor(image: Image.Image, size: int = PATCH) -> torch.Tensor:
    return torch.from_numpy(preprocess(image, size))


# --------------------------------------------------------------------------- datasets


class OrientationDataset(Dataset[tuple[torch.Tensor, int]]):
    """Upright pages, rotated on the fly. Train: random rotation each access. Eval: every
    page at all four rotations, in a fixed order."""

    def __init__(self, images: Sequence[Image.Image], train: bool, seed: int = 0) -> None:
        self.images = list(images)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images) * (1 if self.train else 4)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.train:
            image, k = self.images[idx], int(self.rng.integers(4))
            if self.rng.random() < 0.3:  # robustness to degraded scans
                image, _, _ = degrade(image, self.rng, max_ops=1)
        else:
            image, k = self.images[idx // 4], idx % 4
        return to_tensor(rotate_cw(image, k)), k


class QualityDataset(Dataset[tuple[torch.Tensor, float]]):
    """Random 224 px patches of degraded pages; the target is ``1 - max severity``."""

    def __init__(self, images: Sequence[Image.Image], train: bool, seed: int = 0) -> None:
        self.images = list(images)
        self.train = train
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float]:
        rng = self.rng if self.train else np.random.default_rng(self.seed * 100003 + idx)
        degraded, quality, _ = degrade(self.images[idx], rng, max_ops=2)
        crops = patches(degraded)
        crop = crops[int(rng.integers(len(crops)))] if self.train else crops[-1]
        return to_tensor(crop), float(quality)


class LabeledDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self, items: Sequence[tuple[int, Image.Image]], train: bool, size: int = PATCH
    ) -> None:
        self.items, self.train, self.size = list(items), train, size
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        label, image = self.items[idx]
        if self.train and self.rng.random() < 0.3:
            image, _, _ = degrade(image, self.rng, max_ops=1)
        return to_tensor(image, self.size), label


# ------------------------------------------------------------------------------ model


def build_model(arch: str, num_outputs: int, pretrained: bool) -> nn.Module:
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_outputs)


def fit(
    model: nn.Module,
    loader: DataLoader[Any],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    epochs: int,
    lr: float,
    device: torch.device,
    log: Callable[[str], None] = print,
) -> list[float]:
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, epochs * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    history = []
    for epoch in range(epochs):
        total, n, start = 0.0, 0, time.perf_counter()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(x)
            n += len(x)
        history.append(total / max(n, 1))
        log(
            f"epoch {epoch + 1}/{epochs} loss {history[-1]:.4f} "
            f"({time.perf_counter() - start:.0f}s)"
        )
    return history


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader[Any], device: torch.device
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    model.to(device).eval()
    outs, ys = [], []
    for x, y in loader:
        outs.append(model(x.to(device)).float().cpu().numpy())
        ys.append(np.asarray(y, dtype=np.float64))
    return np.concatenate(outs).astype(np.float64), np.concatenate(ys)


def export_onnx(model: nn.Module, path: Path, meta: ClassifierMeta) -> dict[str, float]:
    """Write ``path`` and its JSON sidecar; check ONNX Runtime matches PyTorch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model.cpu().eval()
    dummy = torch.randn(2, 3, meta.size, meta.size)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    path.with_suffix(".json").write_text(meta.to_json() + "\n", encoding="utf-8", newline="\n")
    clf = OnnxImageClassifier(path, meta)
    with torch.no_grad():
        ref = model(dummy).numpy()
    parity = float(np.abs(clf.run_batch(dummy.numpy()) - ref).max())
    return {"onnx_max_abs_diff": parity}


def latency_ms(path: Path, size: int = PATCH, runs: int = 30) -> float:
    clf = OnnxImageClassifier(path)
    img = Image.new("RGB", (size, size), "white")
    clf.logits([img])
    start = time.perf_counter()
    for _ in range(runs):
        clf.logits([img])
    return (time.perf_counter() - start) / runs * 1000.0


# ------------------------------------------------------------------------ orientation


@dataclass
class OrientationResult:
    metrics: dict[str, Any]
    model_path: Path


def train_orientation(
    roots: Sequence[Path],
    out_dir: Path,
    arch: str = ORIENT_ARCH,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 2e-3,
    limit: int | None = None,
    pretrained: bool = True,
    seed: int = 0,
    device: str = "auto",
    log: Callable[[str], None] = print,
    per_root: int | None = None,
) -> OrientationResult:
    seed_everything(seed)
    dev = pick_device(device)
    train_imgs = [im for _, im in load_split(roots, "train", limit=limit, per_root=per_root)]
    val_imgs = [im for _, im in load_split(roots, "val", limit=limit, per_root=per_root)]
    test = load_split(roots, "test", limit=limit, per_root=per_root)
    log(f"pages: train {len(train_imgs)}, val {len(val_imgs)}, test {len(test)}")

    model = build_model(arch, 4, pretrained)
    loader = DataLoader(
        OrientationDataset(train_imgs, True, seed), batch_size=batch_size, shuffle=True
    )
    history = fit(model, loader, nn.CrossEntropyLoss(label_smoothing=0.05), epochs, lr, dev, log)

    val_logits, val_y = predict(
        model, DataLoader(OrientationDataset(val_imgs, False), batch_size=128), dev
    )
    temperature = fit_temperature(val_logits, val_y.astype(int))

    test_logits, test_y = predict(
        model, DataLoader(OrientationDataset([im for _, im in test], False), batch_size=128), dev
    )
    y = test_y.astype(int)
    probs = softmax(test_logits, temperature)
    pred = probs.argmax(1)
    sources = np.repeat([s for s, _ in test], 4)
    metrics: dict[str, Any] = {
        "task": "orientation",
        "arch": arch,
        "n_train_pages": len(train_imgs),
        "n_test_pages": len(test),
        "epochs": epochs,
        "final_train_loss": history[-1],
        "temperature": temperature,
        "accuracy": float((pred == y).mean()),
        "accuracy_per_rotation": {str(90 * k): float((pred[y == k] == k).mean()) for k in range(4)},
        "accuracy_per_source": {
            s: float((pred[sources == s] == y[sources == s]).mean()) for s in sorted(set(sources))
        },
        "ece_raw": ece(softmax(test_logits), y),
        "ece_calibrated": ece(probs, y),
    }
    model_path = out_dir / "orientation.onnx"
    meta = ClassifierMeta(
        labels=["0", "90", "180", "270"],
        size=PATCH,
        temperature=temperature,
        version=f"{arch}-{seed}",
    )
    metrics.update(export_onnx(model, model_path, meta))
    metrics["latency_ms_cpu"] = latency_ms(model_path)
    (out_dir / "orientation.metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return OrientationResult(metrics, model_path)


# ---------------------------------------------------------------------------- quality


def train_quality(
    roots: Sequence[Path],
    out_dir: Path,
    arch: str = ORIENT_ARCH,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 1e-3,
    limit: int | None = None,
    pretrained: bool = True,
    seed: int = 0,
    device: str = "auto",
    log: Callable[[str], None] = print,
    per_root: int | None = None,
) -> OrientationResult:
    seed_everything(seed)
    dev = pick_device(device)
    train_imgs = [
        im for _, im in load_split(roots, "train", long_side=768, limit=limit, per_root=per_root)
    ]
    test_imgs = [
        im for _, im in load_split(roots, "test", long_side=768, limit=limit, per_root=per_root)
    ]
    log(f"pages: train {len(train_imgs)}, test {len(test_imgs)}")

    model = build_model(arch, 1, pretrained)

    def loss_fn(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Cross-entropy against the soft target keeps gradients alive when the sigmoid saturates.
        return nn.functional.binary_cross_entropy_with_logits(out[:, 0], y.float())

    loader = DataLoader(QualityDataset(train_imgs, True, seed), batch_size=batch_size, shuffle=True)
    history = fit(model, loader, loss_fn, epochs, lr, dev, log)

    # Evaluate per page: mean over the patches of one degraded copy, like the runtime engine.
    model_path = out_dir / "quality.onnx"
    meta = ClassifierMeta(labels=["quality"], size=PATCH, version=f"{arch}-{seed}")
    parity = export_onnx(model, model_path, meta)
    from darpan.quality import QualityEngine

    engine = QualityEngine(OnnxImageClassifier(model_path, meta))
    rng = np.random.default_rng(12345)
    truth, pred = [], []
    for im in test_imgs:
        degraded, q, _ = degrade(im, rng, max_ops=2)
        truth.append(q)
        pred.append(engine.score(degraded))
    t, p = np.asarray(truth), np.asarray(pred)
    metrics: dict[str, Any] = {
        "task": "quality",
        "arch": arch,
        "n_train_pages": len(train_imgs),
        "n_test_pages": len(test_imgs),
        "epochs": epochs,
        "final_train_loss": history[-1],
        "spearman": spearman(t, p),
        "mae": float(np.abs(t - p).mean()),
        **parity,
        "latency_ms_cpu_per_patch": latency_ms(model_path),
    }
    (out_dir / "quality.metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return OrientationResult(metrics, model_path)


# ----------------------------------------------------------------------------- router

# Processed-data folders that map directly onto a router class: CORD is receipts, and a
# `synth-<class>` folder holds one router class.
SOURCE_LABELS = {"cord": "receipt"}


def source_label(folder: str) -> str | None:
    if folder in SOURCE_LABELS:
        return SOURCE_LABELS[folder]
    name = folder.removeprefix("synth-")
    return name if folder.startswith("synth-") and name in CLASS_TO_ID else None


def class_name(folder: str) -> str:
    """Folder name to taxonomy name: ``scientific report`` and ``Scientific-Report`` both work."""
    return folder.strip().lower().replace(" ", "_").replace("-", "_")


def source_name(path: Path) -> str:
    """The file name the split is hashed from. A cached page is ``<original name>.png``, so it
    keeps the split of the page it was made from."""
    inner = Path(path.stem)
    return inner.name if inner.suffix.lower() in IMAGE_SUFFIXES else path.name


def router_paths(
    roots: Sequence[Path], split: str, per_class: int | None = None
) -> dict[str, list[Path]]:
    """Image paths of one split by taxonomy class, from ``SOURCE_LABELS`` folders and from
    ``root/<class>/`` trees. ``per_class`` caps each class (stable hash-ordered subset), so a
    large archive does not drown the small synthetic classes."""
    by_class: dict[str, list[Path]] = {}
    for root in roots:
        label = source_label(root.name)
        for _, path in list_images([root]):
            name = label or class_name(path.parent.name)
            if name in CLASS_TO_ID and split_of(f"{root.name}/{source_name(path)}") == split:
                by_class.setdefault(name, []).append(path)
    return {name: subsample(paths, per_class) for name, paths in sorted(by_class.items())}


def load_resized(path: Path, long_side: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    scale = long_side / max(image.size)
    if scale < 1.0:
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    return image


def labeled_items(
    roots: Sequence[Path],
    split: str,
    long_side: int = 448,
    limit: int | None = None,
    per_class: int | None = None,
) -> list[tuple[int, Image.Image]]:
    """``(class id, image)`` for the router; see ``router_paths`` for the selection."""
    items: list[tuple[int, Image.Image]] = []
    for name, paths in router_paths(roots, split, per_class).items():
        items += [(CLASS_TO_ID[name], load_resized(path, long_side)) for path in paths]
    return items[:limit] if limit else items


def cache_router_pages(
    roots: Sequence[Path],
    out: Path,
    per_class: int | None,
    long_side: int = 448,
    workers: int = 4,
    log: Callable[[str], None] = print,
) -> int:
    """Decode and shrink the pages the router would load, once, in parallel, as
    ``out/<class>/<file name>.png``. Large TIFF archives dominate a run's start-up time; with
    this cache every later run (and both of a kernel's router runs) reads small PNGs instead.
    ``out`` must be named like the folder it caches: the split is hashed from that name."""
    from concurrent.futures import ThreadPoolExecutor

    jobs: list[tuple[Path, Path]] = []
    for split in ("train", "val", "test"):
        for name, paths in router_paths(roots, split, per_class).items():
            jobs += [(path, out / name / f"{path.name}.png") for path in paths]

    def work(job: tuple[Path, Path]) -> None:
        src, dst = job
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        load_resized(src, long_side).save(dst)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(work, jobs), 1):
            if i % 1000 == 0:
                log(f"cached {i}/{len(jobs)} pages")
    log(f"cached {len(jobs)} pages to {out}")
    return len(jobs)


def train_router(
    roots: Sequence[Path],
    out_dir: Path,
    ood_classes: Sequence[str] = (),
    arch: str = ROUTER_ARCH,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    limit: int | None = None,
    pretrained: bool = True,
    seed: int = 0,
    device: str = "auto",
    log: Callable[[str], None] = print,
    per_class: int | None = None,
    size: int = PATCH,
) -> OrientationResult:
    """Image-only router. Classes in ``ood_classes`` are never trained on; they measure OOD
    detection (energy AUROC) and set the ``unknown`` threshold."""
    seed_everything(seed)
    dev = pick_device(device)
    ood_ids = {CLASS_TO_ID[c] for c in ood_classes}

    def split(name: str) -> list[tuple[int, Image.Image]]:
        return labeled_items(roots, name, limit=limit, per_class=per_class)

    train = [it for it in split("train") if it[0] not in ood_ids]
    val_all, test_all = split("val"), split("test")
    val = [it for it in val_all if it[0] not in ood_ids]
    test = [it for it in test_all if it[0] not in ood_ids]
    test_ood = [it for it in test_all if it[0] in ood_ids]
    present = sorted({y for y, _ in train})
    log(
        f"router pages: train {len(train)}, val {len(val)}, test {len(test)}, "
        f"ood {len(test_ood)}; classes {[CLASSES[i] for i in present]}"
    )

    model = build_model(arch, len(CLASSES), pretrained)
    loader = DataLoader(LabeledDataset(train, True, size), batch_size=batch_size, shuffle=True)
    history = fit(model, loader, nn.CrossEntropyLoss(label_smoothing=0.05), epochs, lr, dev, log)

    def logits_of(
        items: list[tuple[int, Image.Image]],
    ) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
        lg, y = predict(model, DataLoader(LabeledDataset(items, False, size), batch_size=64), dev)
        return lg, y.astype(int)

    val_lg, val_y = logits_of(val)
    temperature = fit_temperature(val_lg[:, present], np.searchsorted(present, val_y))
    test_lg, test_y = logits_of(test)
    probs = softmax(test_lg, temperature)
    pred = probs.argmax(1)
    e_in = energy(test_lg, temperature)
    metrics: dict[str, Any] = {
        "task": "router",
        "arch": arch,
        "n_train": len(train),
        "n_test": len(test),
        "classes_trained": [CLASSES[i] for i in present],
        "final_train_loss": history[-1],
        "temperature": temperature,
        "accuracy": float((pred == test_y).mean()),
        "macro_f1": _macro_f1(test_y, pred, present),
        "ece": ece(probs, test_y),
    }
    threshold = float(np.quantile(energy(val_lg, temperature), 0.95))
    if test_ood:
        ood_lg, _ = logits_of(test_ood)
        e_out = energy(ood_lg, temperature)
        metrics["ood_classes"] = list(ood_classes)
        metrics["ood_auroc_energy"] = auroc(e_in, e_out)
        metrics["ood_rejected_at_threshold"] = float((e_out > threshold).mean())
        metrics["in_dist_rejected_at_threshold"] = float((e_in > threshold).mean())
    model_path = out_dir / "router.onnx"
    meta = ClassifierMeta(
        labels=list(CLASSES),
        size=size,
        temperature=temperature,
        ood_threshold=threshold,
        version=f"{arch}-{seed}",
    )
    metrics.update(export_onnx(model, model_path, meta))
    metrics["input_size"] = size
    metrics["latency_ms_cpu"] = latency_ms(model_path, size)
    (out_dir / "router.metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return OrientationResult(metrics, model_path)


def _macro_f1(y: NDArray[np.int_], pred: NDArray[np.int_], classes: Sequence[int]) -> float:
    f1s = []
    for c in classes:
        tp = float(((pred == c) & (y == c)).sum())
        fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))
