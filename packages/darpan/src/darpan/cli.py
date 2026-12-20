"""``darpan`` command line interface (Phase 0 stub)."""

from __future__ import annotations

import hashlib
import json
import mimetypes
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from darpan import __version__
from darpan.schema import SCHEMA_VERSION, DarpanDoc, Provenance, Source, json_schema

app = typer.Typer(help="DarpanAI: structured, verifiable data from documents and screenshots.")


class OutputFormat(StrEnum):
    JSON = "json"
    MD = "md"


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"darpan {__version__} (DarpanDoc schema {SCHEMA_VERSION})")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """DarpanAI command line."""


@app.command()
def parse(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f")] = OutputFormat.JSON,
) -> None:
    """Parse a document or screenshot.

    Phase 0 stub: no pipeline stages exist yet, so the result is an empty DarpanDoc that
    records the source file's identity.
    """
    data = path.read_bytes()
    doc = DarpanDoc(
        source=Source(
            filename=path.name,
            sha256=hashlib.sha256(data).hexdigest(),
            media_type=mimetypes.guess_type(path.name)[0],
            size_bytes=len(data),
        ),
        provenance=Provenance(pipeline_version=__version__),
    )
    if fmt is OutputFormat.JSON:
        typer.echo(doc.model_dump_json(indent=2))
    else:
        typer.echo(f"# {doc.source.filename}\n\n_No content extracted: no pipeline stages yet._")


@app.command()
def schema() -> None:
    """Print the DarpanDoc JSON Schema."""
    typer.echo(json.dumps(json_schema(), indent=2))
