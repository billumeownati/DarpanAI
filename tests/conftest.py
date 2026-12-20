import pytest

from darpan.ocr import RapidOcrEngine
from darpan.pipeline import BaselinePipeline


@pytest.fixture(scope="session")
def ocr_engine() -> RapidOcrEngine:
    """One OCR engine for the whole run: the models load on first use."""
    return RapidOcrEngine()


@pytest.fixture(scope="session")
def ocr_pipeline(ocr_engine: RapidOcrEngine) -> BaselinePipeline:
    return BaselinePipeline(layout=False, ocr_engine=ocr_engine)
