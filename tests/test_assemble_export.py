from PIL import Image

from darpan.assemble import OCR_ONLY, AssembleStage
from darpan.export import to_markdown
from darpan.schema import BBox, RegionType, Source, Word
from darpan.stage import StageContext
from darpan.types import AnalyzedDocument, DetectedRegion, OcrLine


def box(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0=x0, y0=y0, x1=x1, y1=y1)


def line(text: str, b: BBox) -> OcrLine:
    return OcrLine(text=text, bbox=b, conf=0.9, words=[Word(text=text, bbox=b, conf=0.9)])


def analyzed(lines: list[OcrLine], regions: list[DetectedRegion] | None) -> AnalyzedDocument:
    return AnalyzedDocument(
        source=Source(filename="x", sha256="a" * 64, size_bytes=1),
        pages=[Image.new("RGB", (200, 300))],
        lines=[lines],
        regions=[regions] if regions is not None else None,
        model_ids={"layout": "heron"} if regions is not None else {},
    )


def test_line_goes_to_smallest_containing_region() -> None:
    inner = DetectedRegion(RegionType.TITLE, box(10, 10, 100, 40), 0.9)
    outer = DetectedRegion(RegionType.TEXT, box(0, 0, 200, 300), 0.9)
    doc = AssembleStage().run(
        analyzed([line("Hello", box(20, 15, 60, 35))], [outer, inner]), StageContext()
    )
    by_type = {r.type: r for r in doc.pages[0].regions}
    assert [ln.text for ln in by_type[RegionType.TITLE].lines] == ["Hello"]
    assert by_type[RegionType.TEXT].lines == []


def test_orphan_lines_become_ocr_only_text_regions() -> None:
    region = DetectedRegion(RegionType.TABLE, box(0, 0, 50, 50), 0.9)
    doc = AssembleStage().run(
        analyzed([line("far", box(100, 200, 150, 220))], [region]), StageContext()
    )
    orphan = next(r for r in doc.pages[0].regions if r.type is RegionType.TEXT)
    assert orphan.model_ver == OCR_ONLY
    assert orphan.lines[0].text == "far"


def test_without_layout_every_line_is_a_region_in_reading_order() -> None:
    lines = [line("second", box(10, 100, 80, 120)), line("first", box(10, 10, 80, 30))]
    doc = AssembleStage().run(analyzed(lines, None), StageContext())
    regions = doc.pages[0].regions
    assert [r.lines[0].text for r in regions] == ["first", "second"]
    assert [r.id for r in regions] == ["p0-r0", "p0-r1"]


def test_markdown_maps_region_types() -> None:
    regions = [
        DetectedRegion(RegionType.TITLE, box(0, 0, 200, 20), 0.9),
        DetectedRegion(RegionType.SECTION_HEADER, box(0, 30, 200, 50), 0.9),
        DetectedRegion(RegionType.LIST_ITEM, box(0, 60, 200, 80), 0.9),
        DetectedRegion(RegionType.PAGE_FOOTER, box(0, 280, 200, 300), 0.9),
        DetectedRegion(RegionType.PICTURE, box(0, 100, 200, 200), 0.9),
    ]
    lines = [
        line("Big Title", box(5, 2, 100, 18)),
        line("Intro", box(5, 32, 100, 48)),
        line("item one", box(5, 62, 100, 78)),
        line("page 1", box(5, 282, 100, 298)),
    ]
    doc = AssembleStage().run(analyzed(lines, regions), StageContext())
    md = to_markdown(doc)
    assert "# Big Title" in md
    assert "## Intro" in md
    assert "- item one" in md
    assert "*[picture]*" in md
    assert "page 1" not in md  # footers are dropped
