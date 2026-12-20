"""``darpan`` command line interface."""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from darpan import __version__
from darpan.schema import SCHEMA_VERSION, json_schema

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
    layout: Annotated[
        bool, typer.Option(help="Detect layout regions (needs the 'layout' extra).")
    ] = True,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write here, not stdout.")
    ] = None,
) -> None:
    """Parse a PDF or image with the baseline pipeline (OCR, layout, receipt fields)."""
    try:
        from darpan.export import to_markdown
        from darpan.ingest import UnsupportedFileError
        from darpan.pipeline import BaselinePipeline

        pipeline = BaselinePipeline(layout=layout)
        doc = pipeline.parse_path(path)
    except ImportError as exc:
        extra = "layout" if "transformers" in str(exc) or "torch" in str(exc) else "baseline"
        typer.echo(
            f"Missing dependency ({exc.name}). Install with: pip install 'darpan[{extra}]' "
            "(or pass --no-layout to skip layout analysis).",
            err=True,
        )
        raise typer.Exit(2) from exc
    except UnsupportedFileError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc

    text = doc.model_dump_json(indent=2) if fmt is OutputFormat.JSON else to_markdown(doc)
    if output:
        output.write_text(text, encoding="utf-8", newline="\n")
        typer.echo(f"wrote {output}")
    else:
        typer.echo(text)


@app.command()
def schema() -> None:
    """Print the DarpanDoc JSON Schema."""
    typer.echo(json.dumps(json_schema(), indent=2))
