"""Export a DarpanDoc to other formats (Markdown for now)."""

from __future__ import annotations

from darpan.schema import DarpanDoc, Region, RegionType

_SKIPPED = {RegionType.PAGE_HEADER, RegionType.PAGE_FOOTER}


def _text(region: Region) -> str:
    return " ".join(line.text for line in region.lines).strip()


def to_markdown(doc: DarpanDoc) -> str:
    """Markdown in region order. Tables are emitted as plain text until table structure
    recognition lands; page headers and footers are dropped."""
    pages: list[str] = []
    for page in doc.pages:
        blocks: list[str] = []
        for region in page.regions:
            if region.type in _SKIPPED:
                continue
            text = _text(region)
            if region.type is RegionType.PICTURE:
                blocks.append("*[picture]*" if not text else f"*[picture]* {text}")
            elif not text:
                continue
            elif region.type is RegionType.TITLE:
                blocks.append(f"# {text}")
            elif region.type is RegionType.SECTION_HEADER:
                blocks.append(f"## {text}")
            elif region.type is RegionType.LIST_ITEM:
                blocks.append(f"- {text}")
            elif region.type is RegionType.CAPTION:
                blocks.append(f"*{text}*")
            elif region.type is RegionType.FORMULA:
                blocks.append(f"`{text}`")
            else:
                blocks.append(text)
        pages.append("\n\n".join(blocks))
    return "\n\n---\n\n".join(pages) + "\n"
