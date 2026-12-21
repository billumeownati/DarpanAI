"""ONNX image classifier shared by the orientation (M1) and router (M2) models.

``preprocess`` is the single definition of input handling: training imports it, so training
and serving cannot drift apart. Each ``model.onnx`` has a ``model.json`` sidecar holding the
labels, input size, normalization, fitted temperature and OOD threshold.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ClassifierMeta:
    labels: list[str]
    size: int = 224
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    temperature: float = 1.0
    ood_threshold: float | None = None
    version: str = "0"
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)

    @classmethod
    def from_json(cls, text: str) -> ClassifierMeta:
        raw = json.loads(text)
        raw["mean"], raw["std"] = tuple(raw["mean"]), tuple(raw["std"])
        return cls(**raw)


def preprocess(
    image: Image.Image,
    size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> NDArray[np.float32]:
    """RGB, squash to ``size`` x ``size`` (aspect ratio is a useful orientation cue), CHW."""
    rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


class OnnxImageClassifier:
    def __init__(self, model_path: Path, meta: ClassifierMeta | None = None) -> None:
        import onnxruntime as ort

        model_path = Path(model_path)
        if meta is None:
            meta = ClassifierMeta.from_json(model_path.with_suffix(".json").read_text("utf-8"))
        self.meta = meta
        self.model_id = f"{model_path.stem}@{meta.version}"
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name

    def logits(self, images: Sequence[Image.Image]) -> NDArray[np.float64]:
        """Raw (uncalibrated) logits, one row per image."""
        batch = np.stack(
            [preprocess(im, self.meta.size, self.meta.mean, self.meta.std) for im in images]
        )
        return self.run_batch(batch)

    def run_batch(self, batch: NDArray[np.float32]) -> NDArray[np.float64]:
        """Logits for an already preprocessed ``(N, 3, size, size)`` batch."""
        out = self._session.run(None, {self._input: batch})[0]
        return np.asarray(out, dtype=np.float64)
