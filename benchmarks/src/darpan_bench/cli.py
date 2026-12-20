"""``darpan-bench`` command line interface."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Annotated, Any

import typer

from darpan_bench import data
from darpan_bench.report import render_markdown

app = typer.Typer(help="DarpanAI evaluation harness.", no_args_is_help=True)

# Default cap per dataset: keeps a full run to roughly 20 minutes on a laptop CPU.
DEFAULT_LIMITS = {
    "synth-receipt": 150,
    "synth-chat": 100,
    "funsd": 149,
    "cord": 200,
    "doclaynet": 200,
}
SUITES = ("ocr", "layout", "kie")


def _cap(name: str, limit: int | None) -> int:
    return min(DEFAULT_LIMITS[name], limit) if limit else DEFAULT_LIMITS[name]


def _environment() -> dict[str, str]:
    import onnxruntime
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
    }


def _flatten(run: dict[str, Any]) -> dict[str, float]:
    """Numeric metrics of one run, flattened for MLflow."""
    flat: dict[str, float] = {}
    for key, value in run["metrics"].items():
        if isinstance(value, dict):
            flat.update({f"{key}_{k}": float(v) for k, v in value.items() if v is not None})
        elif value is not None:
            flat[key] = float(value)
    for key in ("latency_s_per_page", "latency_s_per_doc"):
        if key in run:
            flat[key] = float(run[key])
    for cls, ap in run.get("per_class_ap", {}).items():
        if ap == ap:  # skip NaN
            flat[f"ap_{cls}"] = float(ap)
    return flat


def _log_mlflow(runs: list[dict[str, Any]], env: dict[str, str], tracking_dir: Path) -> None:
    import mlflow

    tracking_dir.mkdir(parents=True, exist_ok=True)
    db = (tracking_dir / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    mlflow.set_experiment("baseline")
    for run in runs:
        name = "-".join(p for p in (run["suite"], run["dataset"], run.get("mode")) if p)
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "suite": run["suite"],
                    "dataset": run["dataset"],
                    "n": run["n"],
                    "model": run.get("model", "rules"),
                    **{f"env_{k}": v for k, v in env.items()},
                }
            )
            mlflow.log_metrics(_flatten(run))


@app.callback()
def _root() -> None:
    """DarpanAI evaluation harness."""


@app.command()
def run(
    processed: Annotated[Path, typer.Option(help="Processed data root (dvc repro data).")] = Path(
        "data/processed"
    ),
    suites: Annotated[
        str, typer.Option(help=f"Comma-separated subset of {', '.join(SUITES)}.")
    ] = ",".join(SUITES),
    limit: Annotated[int, typer.Option(help="Cap samples per dataset (0 = defaults).")] = 0,
    results: Annotated[Path, typer.Option()] = Path("benchmarks/results/baseline.json"),
    report: Annotated[Path, typer.Option()] = Path("docs/baselines.md"),
    mlruns: Annotated[Path, typer.Option(help="Directory for the MLflow SQLite store.")] = Path(
        "mlruns"
    ),
    no_mlflow: Annotated[bool, typer.Option(help="Skip MLflow logging.")] = False,
) -> None:
    """Run the baseline suites, log to MLflow and write the results table."""
    from darpan.layout import HeronLayoutEngine
    from darpan.ocr import RapidOcrEngine
    from darpan.pipeline import BaselinePipeline
    from darpan_bench import suites as s

    wanted = {x.strip() for x in suites.split(",") if x.strip()}
    if not wanted <= set(SUITES):
        raise typer.BadParameter(f"suites must be a subset of {SUITES}")
    cap = limit or None
    ocr_engine = RapidOcrEngine()
    runs: list[dict[str, Any]] = []

    def done(r: dict[str, Any]) -> None:
        runs.append(r)
        typer.echo(f"  {r['suite']:7} {r['dataset']:14} {r.get('mode', ''):10} n={r['n']}")

    if "ocr" in wanted:
        typer.echo("OCR suite")
        for name, loader, folder in (
            ("synth-receipt", data.load_synth_ocr, "synth-receipt"),
            ("synth-chat", data.load_synth_ocr, "synth-chat"),
            ("funsd", data.load_funsd_ocr, "funsd"),
            ("cord", data.load_cord_ocr, "cord"),
        ):
            done(s.ocr_suite(name, loader(processed / folder, _cap(name, cap)), ocr_engine))

    if "layout" in wanted:
        typer.echo("Layout suite")
        coco, root = data.load_doclaynet(processed / "doclaynet", _cap("doclaynet", cap))
        done(s.layout_suite("doclaynet-val", coco, root, HeronLayoutEngine()))

    if "kie" in wanted:
        typer.echo("KIE suite")
        pipeline = BaselinePipeline(layout=False, ocr_engine=ocr_engine)
        synth = data.load_synth_kie(processed / "synth-receipt", _cap("synth-receipt", cap))
        cord = data.load_cord_kie(processed / "cord", _cap("cord", cap))
        done(s.kie_suite("synth-receipt", synth, pipeline, "oracle"))
        done(s.kie_suite("synth-receipt", synth, pipeline, "end_to_end"))
        done(s.kie_suite("cord", cord, pipeline, "end_to_end"))

    env = _environment()
    payload = {"environment": env, "runs": runs}
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    report.write_text(render_markdown(payload), encoding="utf-8", newline="\n")
    typer.echo(f"wrote {results} and {report}")
    if not no_mlflow:
        _log_mlflow(runs, env, mlruns)
        typer.echo(f"logged {len(runs)} runs to MLflow at {mlruns}")
