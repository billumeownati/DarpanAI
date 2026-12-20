from decimal import Decimal

import pytest

from darpan.kie import extract_receipt_fields, find_amounts, parse_amount, parse_date
from darpan.schema import BBox, DarpanDoc, Line, Page, Provenance, Region, RegionType, Source, Word


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("12.50", "12.50"),
        ("1,234.50", "1234.50"),
        ("12.681,66", "12681.66"),
        ("45,500", "45500"),
        ("1,346,000", "1346000"),
        ("1.234.567", "1234567"),
        ("99", "99"),
        ("12,5", "12.5"),
    ],
)
def test_parse_amount(token: str, expected: str) -> None:
    assert parse_amount(token) == Decimal(expected)


@pytest.mark.parametrize("token", ["1,23,45", "1.2.3"])
def test_parse_amount_rejects_ambiguous(token: str) -> None:
    assert parse_amount(token) is None


def test_find_amounts_skips_percentages() -> None:
    assert [r for r, _ in find_amounts("Tax 12% 528.79")] == ["528.79"]


@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("Date 17/03/2025 12:22", "2025-03-17"),
        ("2025-03-17", "2025-03-17"),
        ("5 Mar 2025", "2025-03-05"),
        ("17.03.25", "2025-03-17"),
    ],
)
def test_parse_date(text: str, iso: str) -> None:
    found = parse_date(text)
    assert found is not None
    assert found[1] == iso


def test_parse_date_rejects_impossible_dates() -> None:
    assert parse_date("31/02/2025") is None
    assert parse_date("no date here") is None


def _line(text: str, x0: float, y0: float, x1: float, y1: float) -> Line:
    box = BBox(x0=x0, y0=y0, x1=x1, y1=y1)
    return Line(words=[Word(text=text, bbox=box, conf=0.9)], bbox=box)


def _doc(lines: list[Line]) -> DarpanDoc:
    regions = [
        Region(id=f"r{i}", type=RegionType.TEXT, bbox=ln.bbox, conf=1.0, lines=[ln])
        for i, ln in enumerate(lines)
    ]
    return DarpanDoc(
        source=Source(filename="x", sha256="a" * 64, size_bytes=1),
        pages=[Page(index=0, width=400, height=600, regions=regions)],
        provenance=Provenance(pipeline_version="t"),
    )


def test_label_and_amount_on_separate_lines_are_paired_by_row() -> None:
    doc = _doc(
        [
            _line("CORNER STORE", 50, 10, 300, 40),
            _line("12/03/2025", 50, 50, 200, 70),
            _line("Subtotal", 10, 300, 100, 320),
            _line("100.00", 300, 301, 380, 321),
            _line("Tax 18%", 10, 330, 100, 350),
            _line("18.00", 300, 331, 380, 351),
            _line("TOTAL", 10, 360, 100, 380),
            _line("118.00", 300, 361, 380, 381),
        ]
    )
    got = {e.field: e for e in extract_receipt_fields(doc)}
    assert got["total"].normalized == "118.00"
    assert got["subtotal"].normalized == "100.00"
    assert got["tax"].normalized == "18.00"  # not the 18 in "18%"
    assert got["date"].normalized == "2025-03-12"
    assert got["merchant_name"].value == "CORNER STORE"
    assert got["total"].evidence == ["r7"]


def test_total_ignores_subtotal_and_item_counts() -> None:
    doc = _doc(
        [
            _line("Sub Total 90.00", 10, 300, 200, 320),
            _line("Total Items 3", 10, 330, 200, 350),
            _line("Total 99.00", 10, 360, 200, 380),
        ]
    )
    got = {e.field: e.normalized for e in extract_receipt_fields(doc)}
    assert got["total"] == "99.00"
    assert got["subtotal"] == "90.00"


def test_missing_fields_are_omitted() -> None:
    # A bare number low on the page: no keyword, no date, not near the top for a merchant.
    assert extract_receipt_fields(_doc([_line("12345", 10, 500, 60, 520)])) == []
    # Text near the top is taken as the merchant, and nothing else is invented.
    fields = {e.field for e in extract_receipt_fields(_doc([_line("hello", 10, 10, 60, 30)]))}
    assert fields == {"merchant_name"}
