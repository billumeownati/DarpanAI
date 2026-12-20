import hashlib
import json
from pathlib import Path

from typer.testing import CliRunner

from darpan import SCHEMA_VERSION, __version__
from darpan.cli import app

runner = CliRunner()


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output
    assert SCHEMA_VERSION in result.output


def test_parse_emits_darpandoc_json(tmp_path: Path) -> None:
    sample = tmp_path / "sample.png"
    sample.write_bytes(b"not really a png")
    result = runner.invoke(app, ["parse", str(sample)])
    assert result.exit_code == 0
    doc = json.loads(result.output)
    assert doc["source"]["sha256"] == hashlib.sha256(b"not really a png").hexdigest()
    assert doc["source"]["media_type"] == "image/png"
    assert doc["pages"] == []


def test_parse_markdown(tmp_path: Path) -> None:
    sample = tmp_path / "note.txt"
    sample.write_text("hi")
    result = runner.invoke(app, ["parse", str(sample), "--format", "md"])
    assert result.exit_code == 0
    assert result.output.startswith("# note.txt")


def test_parse_missing_file_fails() -> None:
    assert runner.invoke(app, ["parse", "does-not-exist.pdf"]).exit_code != 0


def test_schema_command_prints_valid_json() -> None:
    result = runner.invoke(app, ["schema"])
    assert result.exit_code == 0
    assert json.loads(result.output)["title"] == "DarpanDoc"
