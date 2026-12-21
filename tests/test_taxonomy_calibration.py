import numpy as np
import pytest

from darpan.calibration import auroc, ece, energy, fit_temperature, nll, softmax, spearman
from darpan.taxonomy import (
    CLASS_TO_ID,
    CLASSES,
    DOCUMENT_CLASSES,
    RECEIPT,
    ROUTES,
    SCREENSHOT_CLASSES,
    UNKNOWN,
    route,
    runs_receipt_kie,
)


def test_taxonomy_is_consistent() -> None:
    assert len(DOCUMENT_CLASSES) == 16
    assert len(SCREENSHOT_CLASSES) == 8
    assert len(CLASSES) == 25 == len(set(CLASSES))
    assert CLASSES[:16] == DOCUMENT_CLASSES  # RVL-CDIP label ids 0-15 are preserved
    assert UNKNOWN not in CLASS_TO_ID  # `unknown` is never a trained class
    assert set(ROUTES) == {*CLASSES, UNKNOWN}


def test_routes() -> None:
    assert runs_receipt_kie(RECEIPT)
    assert runs_receipt_kie("invoice")
    assert not runs_receipt_kie("chat")
    assert route("never-heard-of-it") == route(UNKNOWN) == ("ocr",)


def test_softmax_rows_sum_to_one() -> None:
    p = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, 0.0]]))
    assert p.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert p[1, 0] == pytest.approx(1.0)  # no overflow on large logits


def test_ece_perfectly_calibrated_and_overconfident() -> None:
    labels = np.array([0, 0, 0, 0])
    sure_right = np.array([[1.0, 0.0]] * 4)
    assert ece(sure_right, labels) == pytest.approx(0.0)
    sure_wrong_half = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert ece(sure_wrong_half, labels) == pytest.approx(0.5)


def test_temperature_scaling_fixes_overconfidence() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    labels = rng.integers(0, 3, n)
    logits = rng.normal(0.0, 1.0, (n, 3))
    logits[np.arange(n), labels] += 1.5  # informative but noisy
    overconfident = logits * 5.0
    t = fit_temperature(overconfident, labels)
    assert t > 3.0
    assert nll(overconfident, labels, t) < nll(overconfident, labels, 1.0)
    assert ece(softmax(overconfident, t), labels) < ece(softmax(overconfident), labels)


def test_energy_is_lower_for_confident_logits() -> None:
    confident, flat = np.array([[9.0, 0.0, 0.0]]), np.array([[0.1, 0.0, 0.0]])
    assert energy(confident)[0] < energy(flat)[0]


def test_auroc() -> None:
    low, high = np.array([0.1, 0.2, 0.3]), np.array([0.8, 0.9])
    assert auroc(low, high) == 1.0
    assert auroc(high, low) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert np.isnan(auroc(low, np.array([])))


def test_spearman() -> None:
    x = np.arange(10.0)
    assert spearman(x, x**3) == pytest.approx(1.0)
    assert spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(spearman(x, np.ones(10)))
    assert spearman(
        np.array([1.0, 1.0, 2.0, 3.0]), np.array([5.0, 5.0, 6.0, 9.0])
    ) == pytest.approx(1.0)
