"""``darpan-data`` command line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from darpan_ml.datasets.registry import load_registry, render_license_table

app = typer.Typer(help="Dataset registry, licenses and fetch/convert tools.", no_args_is_help=True)


@app.command("list")
def list_datasets() -> None:
    """List registered datasets."""
    for s in load_registry():
        flag = "fetch" if s.fetch else "     "
        typer.echo(f"{s.id:16} {flag} {s.restriction:14} {s.verification:11} {s.name}")


@app.command()
def licenses(
    out: Annotated[Path, typer.Option(help="Markdown file to write.")] = Path(
        "docs/data-licenses.md"
    ),
    check: Annotated[bool, typer.Option(help="Fail if the file is out of date.")] = False,
) -> None:
    """Render the license table from the registry."""
    text = render_license_table(load_registry())
    if check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current.replace("\r\n", "\n") != text:
            typer.echo(f"{out} is out of date; run `darpan-data licenses`.", err=True)
            raise typer.Exit(1)
        typer.echo(f"{out} is up to date.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    typer.echo(f"wrote {out}")


@app.command()
def verify() -> None:
    """Compare registry licenses with Hub metadata (needs network). Informational."""
    from huggingface_hub import HfApi

    api = HfApi()
    for s in load_registry():
        if not s.hf_repo:
            continue
        info = api.dataset_info(s.hf_repo)
        hub = info.card_data.license if info.card_data else None
        hub_str = ", ".join(hub) if isinstance(hub, list) else (hub or "none")
        typer.echo(f"{s.id:16} registry={s.license!r:60.60} hub={hub_str}")


@app.command()
def fetch(
    dataset_id: Annotated[str, typer.Argument(help="Registry id, e.g. cord.")],
    out: Annotated[Path, typer.Option(help="Output directory.")],
    split: Annotated[str, typer.Option()] = "train",
    limit: Annotated[int, typer.Option(help="Max rows; 0 means all.")] = 100,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Download a bounded sample and convert it to the normalized format."""
    from darpan_ml.datasets.fetch import fetch as run_fetch

    summary = run_fetch(dataset_id, out, split, limit, seed)
    typer.echo(json.dumps(summary, indent=2))


@app.command()
def manifest(
    root: Annotated[Path, typer.Option(help="Directory holding dataset outputs.")] = Path(
        "data/processed"
    ),
    out: Annotated[Path, typer.Option()] = Path("data/manifest.json"),
) -> None:
    """Aggregate every ``summary.json`` under ``root`` into one manifest."""
    entries = [json.loads(p.read_text("utf-8")) for p in sorted(root.glob("*/summary.json"))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8", newline="\n")
    typer.echo(f"{len(entries)} datasets -> {out}")


@app.command()
def eda(
    processed: Annotated[Path, typer.Option()] = Path("data/processed"),
    out: Annotated[Path, typer.Option()] = Path("docs/eda.md"),
    figures: Annotated[Path, typer.Option()] = Path("docs/eda"),
) -> None:
    """Generate the EDA report and figures from processed data."""
    from darpan_ml.datasets.eda import run_eda

    run_eda(processed, out, figures)
    typer.echo(f"wrote {out} and figures in {figures}")
