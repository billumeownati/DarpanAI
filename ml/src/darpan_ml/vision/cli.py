"""``darpan-train``: train, calibrate and export the orientation, quality and router models."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from darpan_ml.vision.sources import DEFAULT_SOURCES, SCREEN_SOURCES

app = typer.Typer(help="Train and export DarpanAI vision models.", no_args_is_help=True)

Data = Annotated[Path, typer.Option(help="Processed data root (dvc repro data).")]
PerRoot = Annotated[
    int, typer.Option(help="Cap pages per source folder (0 = all); for large archives.")
]
Out = Annotated[Path, typer.Option(help="Where to write the ONNX model, sidecar and metrics.")]


def _roots(data: Path, extra: list[Path] | None, screens: bool = False) -> list[Path]:
    names = (*DEFAULT_SOURCES, *(SCREEN_SOURCES if screens else ()))
    return [data / name for name in names if (data / name).exists()] + list(extra or [])


@app.callback()
def _root() -> None:
    """Training entry points."""


@app.command()
def orientation(
    data: Data = Path("data/processed"),
    out: Out = Path("models"),
    extra: Annotated[list[Path] | None, typer.Option(help="More upright-page folders.")] = None,
    epochs: int = 5,
    batch_size: int = 64,
    limit: Annotated[int, typer.Option(help="Cap pages per split (0 = all).")] = 0,
    pretrained: bool = True,
    device: str = "auto",
    seed: int = 0,
    per_root: PerRoot = 0,
) -> None:
    """Train the 4-way rotation classifier (M1a)."""
    from darpan_ml.vision.train import train_orientation

    result = train_orientation(
        _roots(data, extra),
        out,
        epochs=epochs,
        batch_size=batch_size,
        limit=limit or None,
        pretrained=pretrained,
        device=device,
        seed=seed,
        per_root=per_root or None,
    )
    typer.echo(result.metrics)


@app.command()
def quality(
    data: Data = Path("data/processed"),
    out: Out = Path("models"),
    extra: Annotated[list[Path] | None, typer.Option()] = None,
    epochs: int = 5,
    batch_size: int = 64,
    limit: int = 0,
    pretrained: bool = True,
    device: str = "auto",
    seed: int = 0,
    per_root: PerRoot = 0,
) -> None:
    """Train the patch-based quality regressor (M1b)."""
    from darpan_ml.vision.train import train_quality

    result = train_quality(
        _roots(data, extra),
        out,
        epochs=epochs,
        batch_size=batch_size,
        limit=limit or None,
        pretrained=pretrained,
        device=device,
        seed=seed,
        per_root=per_root or None,
    )
    typer.echo(result.metrics)


@app.command()
def router(
    data: Data = Path("data/processed"),
    out: Out = Path("models"),
    extra: Annotated[
        list[Path] | None, typer.Option(help="Folders laid out as <class>/*.png.")
    ] = None,
    ood_class: Annotated[
        list[str] | None, typer.Option(help="Class held out to test OOD detection.")
    ] = None,
    epochs: int = 5,
    batch_size: int = 32,
    limit: int = 0,
    pretrained: bool = True,
    device: str = "auto",
    seed: int = 0,
    per_class: Annotated[int, typer.Option(help="Cap pages per class and split (0 = all).")] = 0,
    size: Annotated[
        int, typer.Option(help="Square input size; stored in the model metadata.")
    ] = 224,
) -> None:
    """Train the image-only router (M2) with temperature scaling and an OOD threshold."""
    from darpan_ml.vision.train import train_router

    roots = _roots(data, extra, screens=True)
    result = train_router(
        roots,
        out,
        ood_classes=ood_class or [],
        epochs=epochs,
        batch_size=batch_size,
        limit=limit or None,
        pretrained=pretrained,
        device=device,
        seed=seed,
        per_class=per_class or None,
        size=size,
    )
    typer.echo(result.metrics)


@app.command()
def external(
    out: Annotated[Path, typer.Option(help="Output folder: <class>/*.png.")] = Path(
        "data/processed/ext-screens"
    ),
    odyssey: Annotated[Path | None, typer.Option(help="GUI-Odyssey sample folder.")] = None,
    osworld: Annotated[
        list[Path] | None, typer.Option(help="Extracted OSWorld-Auth folder (repeatable).")
    ] = None,
    deskforge: Annotated[Path | None, typer.Option(help="Extracted DeskForge-1M shard.")] = None,
    cap: Annotated[int, typer.Option(help="Most screens per class and source.")] = 300,
) -> None:
    """Map sampled open screenshot datasets onto router classes (downsized PNGs + manifest)."""
    from darpan_ml.vision.external import build

    build(out, odyssey, list(osworld or []), deskforge, cap, log=typer.echo)


@app.command()
def cache(
    extra: Annotated[
        list[Path], typer.Option(help="Folders laid out as <class>/*.tif (repeatable).")
    ],
    out: Annotated[Path, typer.Option(help="Cache folder: <class>/*.png.")],
    per_class: Annotated[int, typer.Option(help="Cap pages per class and split (0 = all).")] = 0,
    long_side: int = 448,
    workers: int = 4,
) -> None:
    """Decode and shrink large page archives once, in parallel, for faster router runs."""
    from darpan_ml.vision.train import cache_router_pages

    cache_router_pages(list(extra), out, per_class or None, long_side, workers, log=typer.echo)
