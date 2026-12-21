"""Rule-based key-field extraction for receipts (the baseline for learned KIE).

Fields: ``merchant_name``, ``date``, ``subtotal``, ``tax``, ``total``. Rules work on OCR lines
and use geometry to pair a keyword ("Total") with the amount on the same row, because OCR
engines usually emit label and value as separate lines.

Confidences are the mean OCR word confidence of the evidence line. They are *not* calibrated
probabilities of the field being correct; calibration comes with the trust layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from darpan.schema import BBox, DarpanDoc, Entity
from darpan.stage import StageContext
from darpan.taxonomy import runs_receipt_kie

_NUMBER = re.compile(r"\d[\d.,]*\d|\d")
_SUBTOTAL = re.compile(r"sub[\s\-]?total", re.I)
_GRAND_TOTAL = re.compile(r"grand[\s\-]?total", re.I)
_TOTAL = re.compile(r"(?<![a-z])total(?![a-z])(?!\s*(items?|qty|quantity|savings?|discount))", re.I)
_TAX = re.compile(r"(?<![a-z])(tax|gst|vat|cgst|sgst|igst)(?![a-z])", re.I)

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_DATE_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DATE_DMY = re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?!\d)")
_DATE_NAMED = re.compile(r"(?<!\d)(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?,?\s+(\d{4})(?!\d)")


def parse_amount(token: str) -> Decimal | None:
    """Parse one numeric token such as ``1,234.50``, ``12.681,66`` or ``45,500``."""
    t = token.strip()
    if "," in t and "." in t:
        decimal_sep = "," if t.rfind(",") > t.rfind(".") else "."
        group_sep = "." if decimal_sep == "," else ","
        t = t.replace(group_sep, "").replace(decimal_sep, ".")
    elif "," in t:
        parts = t.split(",")
        if all(len(p) == 3 for p in parts[1:]):
            t = "".join(parts)
        elif len(parts) == 2 and len(parts[1]) in (1, 2):
            t = ".".join(parts)
        else:
            return None
    elif "." in t:
        parts = t.split(".")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            pass
        elif all(len(p) == 3 for p in parts[1:]):
            t = "".join(parts)
        else:
            return None
    try:
        return Decimal(t)
    except InvalidOperation:
        return None


def find_amounts(text: str) -> list[tuple[str, Decimal]]:
    """Amounts in ``text`` as ``(raw, value)``, skipping percentages."""
    found = []
    for m in _NUMBER.finditer(text):
        if text[m.end() : m.end() + 1] == "%":
            continue
        value = parse_amount(m.group())
        if value is not None:
            found.append((m.group(), value))
    return found


def parse_date(text: str) -> tuple[str, str] | None:
    """First date in ``text`` as ``(raw, iso)``. Numeric dates are read day-first."""
    for pattern, order in ((_DATE_ISO, "ymd"), (_DATE_DMY, "dmy"), (_DATE_NAMED, "dMy")):
        m = pattern.search(text)
        if not m:
            continue
        a, b, c = m.groups()
        try:
            if order == "ymd":
                d = date(int(a), int(b), int(c))
            elif order == "dmy":
                year = int(c) + (2000 if len(c) == 2 else 0)
                d = date(year, int(b), int(a))
            else:
                d = date(int(c), _MONTHS[b.lower()], int(a))
        except (ValueError, KeyError):
            continue
        return m.group(), d.isoformat()
    return None


@dataclass
class _Line:
    text: str
    bbox: BBox
    conf: float
    region_id: str


def _lines(doc: DarpanDoc) -> list[_Line]:
    out = []
    for page in doc.pages:
        for region in page.regions:
            for line in region.lines:
                if not line.words:
                    continue
                conf = sum(w.conf for w in line.words) / len(line.words)
                out.append(_Line(line.text, line.bbox, conf, region.id))
    return out


def _y_overlap(a: BBox, b: BBox) -> float:
    inter = min(a.y1, b.y1) - max(a.y0, b.y0)
    return inter / max(1e-9, min(a.height, b.height))


def _amount_for(
    key: _Line, match_end: int, lines: list[_Line]
) -> tuple[_Line, str, Decimal] | None:
    """The amount belonging to a keyword: same line, else right on the same row, else below."""
    same = find_amounts(key.text[match_end:])
    if same:
        raw, value = same[-1]
        return key, raw, value
    row = [
        ln
        for ln in lines
        if ln is not key and _y_overlap(key.bbox, ln.bbox) >= 0.5 and ln.bbox.x0 >= key.bbox.x1 - 2
    ]
    for ln in sorted(row, key=lambda ln: ln.bbox.x0):
        amounts = find_amounts(ln.text)
        if amounts:
            return ln, amounts[-1][0], amounts[-1][1]
    below = [
        ln
        for ln in lines
        if ln is not key and 0 <= ln.bbox.y0 - key.bbox.y1 <= 1.5 * key.bbox.height
    ]
    for ln in sorted(below, key=lambda ln: (ln.bbox.y0, ln.bbox.x0)):
        amounts = find_amounts(ln.text)
        if amounts:
            return ln, amounts[-1][0], amounts[-1][1]
    return None


def _entity(field: str, line: _Line, raw: str, normalized: str) -> Entity:
    return Entity(
        field=field,
        value=raw,
        normalized=normalized,
        conf=line.conf,
        evidence=[line.region_id],
        grounded=True,
    )


def _money(value: Decimal) -> str:
    return format(value, "f")


def extract_receipt_fields(doc: DarpanDoc) -> list[Entity]:
    """Run the rules over ``doc`` and return the entities found (at most one per field)."""
    lines = _lines(doc)
    entities: list[Entity] = []

    def first_amount(field: str, pattern: re.Pattern[str], skip: re.Pattern[str] | None) -> None:
        for key in lines:
            if skip and skip.search(key.text):
                continue
            m = pattern.search(key.text)
            if not m:
                continue
            hit = _amount_for(key, m.end(), lines)
            if hit:
                line, raw, value = hit
                entities.append(_entity(field, line, raw, _money(value)))
                return

    first_amount("subtotal", _SUBTOTAL, None)
    # Prefer an explicit "grand total"; otherwise the first plain "total" row.
    first_amount("total", _GRAND_TOTAL, None)
    if not any(e.field == "total" for e in entities):
        first_amount("total", _TOTAL, _SUBTOTAL)
    first_amount("tax", _TAX, None)

    for line in lines:
        found = parse_date(line.text)
        if found:
            entities.append(_entity("date", line, found[0], found[1]))
            break

    top = [ln for ln in lines if ln.bbox.y0 <= 0.3 * (doc.pages[0].height if doc.pages else 1)]
    for line in top:
        letters = sum(c.isalpha() for c in line.text)
        if letters >= 3 and letters / len(line.text) >= 0.6 and not parse_date(line.text):
            entities.append(_entity("merchant_name", line, line.text, line.text))
            break
    return entities


class ReceiptKieStage:
    name = "kie_rules"
    version = "1"

    def run(self, inp: DarpanDoc, ctx: StageContext) -> DarpanDoc:
        # Without a router every input is treated as a possible receipt (the baseline).
        if inp.classification is None or runs_receipt_kie(inp.classification.label):
            inp.entities = [*inp.entities, *extract_receipt_fields(inp)]
        return inp
