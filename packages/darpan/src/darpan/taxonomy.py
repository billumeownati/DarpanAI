"""Router label space and the extractors each label is sent to.

Documents use the 16 RVL-CDIP classes. Screenshots use eight classes defined here. ``receipt``
is a deliberate addition (25 classes): the receipt extractor is the pipeline's first
field-extraction target, and RVL-CDIP has no receipt class. ``unknown`` is not a trained
class: it is what the router outputs when out-of-distribution detection rejects an input.
"""

from __future__ import annotations

UNKNOWN = "unknown"

DOCUMENT_CLASSES: tuple[str, ...] = (
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific_report",
    "scientific_publication",
    "specification",
    "file_folder",
    "news_article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
)  # RVL-CDIP order (label ids 0-15)

SCREENSHOT_CLASSES: tuple[str, ...] = (
    "chat",
    "web_page",
    "mobile_app",
    "code_ide",
    "dashboard_chart",
    "payment_confirmation",
    "dialog_error",
    "spreadsheet",
)

RECEIPT = "receipt"

# Index in this tuple is the label id used by the trained router.
CLASSES: tuple[str, ...] = (*DOCUMENT_CLASSES, RECEIPT, *SCREENSHOT_CLASSES)
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

# Extractor groups per class. ``layout`` is DocLayNet-style layout analysis, ``receipt_kie``
# the receipt field rules, ``ui`` the screenshot UI-element path (Phase 8).
ROUTES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(DOCUMENT_CLASSES, ("ocr", "layout")),
    "invoice": ("ocr", "layout", "receipt_kie"),
    "form": ("ocr", "layout"),
    "handwritten": ("ocr",),
    RECEIPT: ("ocr", "receipt_kie"),
    **dict.fromkeys(SCREENSHOT_CLASSES, ("ocr", "ui")),
    "payment_confirmation": ("ocr", "ui", "receipt_kie"),
    UNKNOWN: ("ocr",),
}


def route(label: str) -> tuple[str, ...]:
    """Extractor groups for ``label``; unrecognized labels get the safest path (OCR only)."""
    return ROUTES.get(label, ROUTES[UNKNOWN])


def runs_receipt_kie(label: str) -> bool:
    return "receipt_kie" in route(label)
