import pytest
from pydantic import ValidationError

from darpan.schema import (
    SCHEMA_VERSION,
    BBox,
    DarpanDoc,
    Provenance,
    Source,
    json_schema,
)

SHA = "a" * 64


def make_doc() -> DarpanDoc:
    return DarpanDoc(
        source=Source(filename="x.png", sha256=SHA, size_bytes=1),
        provenance=Provenance(pipeline_version="0.0.0"),
    )


def test_bbox_rejects_inverted_corners() -> None:
    with pytest.raises(ValidationError):
        BBox(x0=10, y0=0, x1=5, y1=5)


def test_bbox_dimensions() -> None:
    box = BBox(x0=1, y0=2, x1=4, y1=8)
    assert (box.width, box.height) == (3, 6)


def test_doc_roundtrips_through_json() -> None:
    doc = make_doc()
    assert DarpanDoc.model_validate_json(doc.model_dump_json()) == doc
    assert doc.schema_version == SCHEMA_VERSION


def test_unknown_fields_are_rejected() -> None:
    payload = make_doc().model_dump()
    payload["surprise"] = 1
    with pytest.raises(ValidationError):
        DarpanDoc.model_validate(payload)


def test_source_requires_valid_sha256() -> None:
    with pytest.raises(ValidationError):
        Source(filename="x", sha256="not-a-hash", size_bytes=0)


def test_json_schema_describes_document() -> None:
    schema = json_schema()
    assert schema["title"] == "DarpanDoc"
    assert "pages" in schema["properties"]  # type: ignore[operator]
