"""Synthetic image degradations with a known severity, for training and testing quality models.

Each degradation takes a severity in [0, 1] (0 = untouched, 1 = destroyed). Severities are
scaled so that equal values hurt OCR by a roughly similar amount; ``benchmarks`` checks this
against real OCR recall, because the label is only useful if it tracks what the pipeline cares
about. ``quality = 1 - max severity`` of the degradations applied.
"""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageEnhance, ImageFilter

Degradation = Callable[[Image.Image, float, np.random.Generator], Image.Image]


def blur(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    sigma = s * 0.006 * max(image.size)  # relative to page size
    return image.filter(ImageFilter.GaussianBlur(sigma)) if sigma > 0.05 else image


def motion_blur(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    length = int(s * 0.012 * max(image.size))
    if length < 2:
        return image
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    horizontal = bool(rng.integers(2))
    acc = np.zeros_like(arr)
    for shift in range(length):
        acc += np.roll(arr, shift, axis=1 if horizontal else 0)
    return Image.fromarray(np.clip(acc / length, 0, 255).astype(np.uint8))


def noise(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    grain = rng.normal(0.0, s * 70.0, size=arr.shape[:2]).astype(np.float32)
    arr = arr + grain[:, :, None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def jpeg(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=max(3, round(95 - 92 * s)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def downscale(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    factor = max(0.08, 1.0 - 0.9 * s)
    small = image.resize(
        (max(1, round(image.width * factor)), max(1, round(image.height * factor))),
        Image.Resampling.BILINEAR,
    )
    return small.resize(image.size, Image.Resampling.BILINEAR)


def low_contrast(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    return ImageEnhance.Contrast(image.convert("RGB")).enhance(max(0.05, 1.0 - 0.9 * s))


def low_light(image: Image.Image, s: float, rng: np.random.Generator) -> Image.Image:
    return ImageEnhance.Brightness(image.convert("RGB")).enhance(max(0.1, 1.0 - 0.85 * s))


DEGRADATIONS: dict[str, Degradation] = {
    "blur": blur,
    "motion_blur": motion_blur,
    "noise": noise,
    "jpeg": jpeg,
    "downscale": downscale,
    "low_contrast": low_contrast,
    "low_light": low_light,
}


def degrade(
    image: Image.Image, rng: np.random.Generator, max_ops: int = 2
) -> tuple[Image.Image, float, list[str]]:
    """Apply 0..``max_ops`` random degradations. Returns ``(image, quality, op names)``."""
    n_ops = int(rng.integers(0, max_ops + 1))
    names = list(rng.choice(list(DEGRADATIONS), size=n_ops, replace=False)) if n_ops else []
    severity = 0.0
    out = image.convert("RGB")
    for name in names:
        s = float(rng.uniform(0.05, 1.0))
        out = DEGRADATIONS[name](out, s, rng)
        severity = max(severity, s)
    return out, 1.0 - severity, [str(n) for n in names]


def apply(image: Image.Image, name: str, severity: float, seed: int = 0) -> Image.Image:
    """One named degradation at a fixed severity (deterministic for a given seed)."""
    return DEGRADATIONS[name](image.convert("RGB"), severity, np.random.default_rng(seed))


def to_array(image: Image.Image) -> NDArray[np.uint8]:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)
