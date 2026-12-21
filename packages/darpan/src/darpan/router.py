"""Router: classify an input into the 25-class taxonomy, or reject it as ``unknown``."""

from __future__ import annotations

from PIL import Image

from darpan.calibration import energy, softmax
from darpan.onnx_classifier import OnnxImageClassifier
from darpan.schema import Classification
from darpan.taxonomy import UNKNOWN


class RouterEngine:
    def __init__(self, classifier: OnnxImageClassifier) -> None:
        self.classifier = classifier
        self.model_id = classifier.model_id

    def classify(self, image: Image.Image) -> Classification:
        meta = self.classifier.meta
        logits = self.classifier.logits([image])
        probs = softmax(logits, meta.temperature)[0]
        top = int(probs.argmax())
        score = float(energy(logits, meta.temperature)[0])
        rejected = meta.ood_threshold is not None and score > meta.ood_threshold
        return Classification(
            label=UNKNOWN if rejected else meta.labels[top],
            conf=float(probs[top]),
            ood_score=score,
        )
