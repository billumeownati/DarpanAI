"""``darpan-synth`` command line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from darpan_ml.synth.generate import KINDS, Kind, generate

app = typer.Typer(help="darpan-synth: synthetic documents and screenshots.", no_args_is_help=True)


@app.callback()
def _root() -> None:
    """darpan-synth command line."""


@app.command("generate")
def generate_cmd(
    kind: Annotated[str, typer.Argument(help=f"One of: {', '.join(KINDS)}.")],
    out: Annotated[Path, typer.Option(help="Output directory.")],
    count: Annotated[int, typer.Option(min=1)] = 100,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Generate labelled samples (PNG + DarpanDoc JSON ground truth)."""
    if kind not in KINDS:
        raise typer.BadParameter(f"kind must be one of {', '.join(KINDS)}")
    n = generate(kind, count, out, seed)
    typer.echo(f"wrote {n} {kind} samples to {out}")


__all__ = ["Kind", "app"]
