"""Page orientation: 0/90/180/270 classification and correction.

Convention: class ``k`` means the page was rotated ``k * 90`` degrees clockwise from upright.
:func:`upright` undoes that. ``Page.rotation`` records the degrees applied to normalize, counter-
clockwise (``90 * k``).
"""

from __future__ import annotations

from PIL import Image

from darpan.calibration import softmax
from darpan.onnx_classifier import OnnxImageClassifier

_CW = {
    0: None,
    1: Image.Transpose.ROTATE_270,  # PIL rotates counterclockwise, so 270 CCW = 90 CW
    2: Image.Transpose.ROTATE_180,
    3: Image.Transpose.ROTATE_90,
}


def rotate_cw(image: Image.Image, k: int) -> Image.Image:
    """Rotate ``k * 90`` degrees clockwise (lossless)."""
    op = _CW[k % 4]
    return image if op is None else image.transpose(op)


def upright(image: Image.Image, k: int) -> Image.Image:
    """Undo a clockwise rotation of ``k * 90`` degrees."""
    return rotate_cw(image, (4 - k) % 4)


class OrientationEngine:
    """Predicts the clockwise rotation class of a page. Low-confidence pages are left as is."""

    def __init__(self, classifier: OnnxImageClassifier, min_conf: float = 0.6) -> None:
        self.classifier = classifier
        self.min_conf = min_conf
        self.model_id = classifier.model_id

    def predict(self, image: Image.Image) -> tuple[int, float]:
        probs = softmax(self.classifier.logits([image]), self.classifier.meta.temperature)[0]
        k = int(probs.argmax())
        return k, float(probs[k])

    def correction(self, image: Image.Image) -> tuple[int, float]:
        """Class to undo, and its confidence. 0 when the model is not confident enough."""
        k, conf = self.predict(image)
        return (k if conf >= self.min_conf else 0), conf
