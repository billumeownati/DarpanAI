import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from typer.testing import CliRunner

from darpan import SCHEMA_VERSION, __version__
from darpan.cli import app
from darpan.schema import DarpanDoc

runner = CliRunner()


def text_image(path: Path, text: str = "TOTAL 42.50") -> Path:
    img = Image.new("RGB", (640, 140), "white")
    ImageDraw.Draw(img).text((20, 40), text, fill="black", font=ImageFont.load_default(size=48))
    img.save(path)
    return path


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output
    assert SCHEMA_VERSION in result.output


def test_schema_command_prints_valid_json() -> None:
    result = runner.invoke(app, ["schema"])
    assert result.exit_code == 0
    assert json.loads(result.output)["title"] == "DarpanDoc"


def test_parse_missing_file_fails() -> None:
    assert runner.invoke(app, ["parse", "does-not-exist.pdf"]).exit_code != 0


def test_parse_unsupported_file_exits_1(tmp_path: Path) -> None:
    bad = tmp_path / "notes.txt"
    bad.write_text("just text")
    result = runner.invoke(app, ["parse", str(bad), "--no-layout"])
    assert result.exit_code == 1
    assert "unsupported file type" in result.output


@pytest.mark.models
def test_parse_json_roundtrips_as_darpandoc(tmp_path: Path) -> None:
    sample = text_image(tmp_path / "t.png")
    result = runner.invoke(app, ["parse", str(sample), "--no-layout"])
    assert result.exit_code == 0, result.output
    doc = DarpanDoc.model_validate_json(result.stdout)
    words = [
        w.text.upper() for p in doc.pages for r in p.regions for ln in r.lines for w in ln.words
    ]
    assert "TOTAL" in words
    assert {e.field: e.normalized for e in doc.entities}.get("total") == "42.50"


@pytest.mark.models
def test_parse_markdown_to_file(tmp_path: Path) -> None:
    sample = text_image(tmp_path / "t.png", "Hello World")
    out = tmp_path / "out.md"
    result = runner.invoke(app, ["parse", str(sample), "--no-layout", "-f", "md", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "hello" in out.read_text("utf-8").lower()
