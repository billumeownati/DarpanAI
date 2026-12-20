from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest

from darpan.schema import DarpanDoc
from darpan_ml.synth.generate import generate, render_sample
from darpan_ml.synth.render import Renderer, words_filter


@pytest.fixture(scope="module")
def renderer() -> Iterator[Renderer]:
    try:
        r = Renderer().__enter__()
    except Exception as exc:  # Chromium not installed: `uv run playwright install chromium`
        pytest.skip(f"Chromium unavailable: {exc}")
    try:
        yield r
    finally:
        r.__exit__(None, None, None)


def test_words_filter_wraps_and_escapes() -> None:
    assert str(words_filter("a <b>")) == '<span class="w">a</span> <span class="w">&lt;b&gt;</span>'


@pytest.mark.parametrize("kind", ["receipt", "chat"])
def test_boxes_are_inside_page_and_region(renderer: Renderer, kind: str) -> None:
    _, doc = render_sample(renderer, kind, seed=5, index=0)  # type: ignore[arg-type]
    page = doc.pages[0]
    tol = 1.5
    assert page.regions
    for region in page.regions:
        assert region.bbox.x1 <= page.width + tol
        assert region.bbox.y1 <= page.height + tol
        for line in region.lines:
            for w in line.words:
                assert w.bbox.x0 >= region.bbox.x0 - tol
                assert w.bbox.x1 <= region.bbox.x1 + tol
                assert w.bbox.y0 >= region.bbox.y0 - tol
                assert w.bbox.y1 <= region.bbox.y1 + tol


def test_generation_is_deterministic(renderer: Renderer) -> None:
    a_png, a = render_sample(renderer, "receipt", seed=7, index=3)
    b_png, b = render_sample(renderer, "receipt", seed=7, index=3)
    assert a_png.png == b_png.png
    assert a == b
    _, c = render_sample(renderer, "receipt", seed=8, index=3)
    assert c.entities != a.entities


def test_receipt_amounts_are_consistent(renderer: Renderer) -> None:
    for index in range(5):
        _, doc = render_sample(renderer, "receipt", seed=11, index=index)
        norm = {
            e.field: e.normalized for e in doc.entities if e.field in {"subtotal", "tax", "total"}
        }
        items = [Decimal(e.normalized or "0") for e in doc.entities if e.field == "item_price"]
        assert sum(items) == Decimal(norm["subtotal"] or "0")
        total = Decimal(norm["subtotal"] or "0") + Decimal(norm["tax"] or "0")
        assert total == Decimal(norm["total"] or "0")


def test_chat_entities_cover_contact_and_messages(renderer: Renderer) -> None:
    _, doc = render_sample(renderer, "chat", seed=2, index=1)
    fields = {e.field for e in doc.entities}
    assert "contact_name" in fields
    assert fields & {"message_incoming", "message_outgoing"}
    assert all(e.evidence for e in doc.entities)


def test_generate_writes_dataset(tmp_path: Path, renderer: Renderer) -> None:
    assert generate("receipt", 2, tmp_path, seed=1, renderer=renderer) == 2
    assert len(list((tmp_path / "images").glob("*.png"))) == 2
    doc = DarpanDoc.model_validate_json(
        (tmp_path / "labels" / "receipt_00000.json").read_text("utf-8")
    )
    assert doc.source.media_type == "image/png"
    assert len((tmp_path / "index.jsonl").read_text("utf-8").splitlines()) == 2
