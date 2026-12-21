"""No-reference image quality heuristics: the baseline for the learned quality model (M1).

Blur is the variance of the Laplacian on a fixed-size grayscale copy (so it does not depend on
page resolution); contrast is the grayscale standard deviation. The combined ``score`` uses
hand-set constants: it is a baseline, not a calibrated quantity.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from darpan.onnx_classifier import OnnxImageClassifier
from darpan.schema import Quality

REF_SIDE = 1024


def _gray(image: Image.Image) -> NDArray[np.float64]:
    g = image.convert("L")
    scale = REF_SIDE / max(g.size)
    if scale < 1.0:
        g = g.resize((max(1, round(g.width * scale)), max(1, round(g.height * scale))))
    return np.asarray(g, dtype=np.float64)


def laplacian_variance(gray: NDArray[np.float64]) -> float:
    if min(gray.shape) < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def heuristic_quality(image: Image.Image) -> Quality:
    gray = _gray(image)
    blur = laplacian_variance(gray)
    contrast = float(gray.std())
    blur_s = min(1.0, np.log10(1.0 + blur) / 3.0)
    contrast_s = min(1.0, contrast / 64.0)
    return Quality(score=float(0.6 * blur_s + 0.4 * contrast_s), blur=blur, contrast=contrast)


PATCH = 224
PAGE_SIDE = 768


def patches(image: Image.Image) -> list[Image.Image]:
    """Up to five 224 px crops (corners and centre) of the page at a fixed working size.

    Quality is judged on native-resolution patches: squashing a whole page to 224 px would
    hide blur and compression artifacts.
    """
    rgb = image.convert("RGB")
    scale = PAGE_SIDE / max(rgb.size)
    rgb = rgb.resize(
        (max(PATCH, round(rgb.width * scale)), max(PATCH, round(rgb.height * scale))),
        Image.Resampling.LANCZOS,
    )
    w, h = rgb.size
    xs, ys = (0, w - PATCH), (0, h - PATCH)
    boxes = [(x, y) for x in xs for y in ys] + [((w - PATCH) // 2, (h - PATCH) // 2)]
    return [rgb.crop((x, y, x + PATCH, y + PATCH)) for x, y in boxes]


class QualityEngine:
    """Learned quality score: mean of a patch regressor's sigmoid output over :func:`patches`."""

    def __init__(self, classifier: OnnxImageClassifier) -> None:
        self.classifier = classifier
        self.model_id = classifier.model_id

    def score(self, image: Image.Image) -> float:
        z = self.classifier.logits(patches(image))[:, 0]
        return float(np.mean(1.0 / (1.0 + np.exp(-z))))

    def quality(self, image: Image.Image) -> Quality:
        base = heuristic_quality(image)
        return Quality(score=self.score(image), blur=base.blur, contrast=base.contrast)
