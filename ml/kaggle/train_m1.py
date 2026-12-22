"""Kaggle kernel: train orientation, quality and router models on a GPU.

Runs as a Kaggle *script* kernel (see kernel-metadata.json). It clones this repository,
installs the two packages it needs (not the whole workspace), trains with ``darpan-train`` and
leaves ONNX models and metrics in /kaggle/working/models.

Attached datasets: debayankhan/darpan-processed (private), uditamin/rvl-cdip-small (RVL-CDIP
pages, one folder per class) and, optionally, debayankhan/darpan-src, a snapshot of
``packages/darpan`` and ``ml`` that pins the exact code. Without it the repository is cloned.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

BRANCH = os.environ.get("DARPAN_BRANCH", "main")
REPO = "https://github.com/billumeownati/DarpanAI"
WORK = Path("/kaggle/working")
OUT = WORK / "models"
EPOCHS = int(os.environ.get("DARPAN_EPOCHS", "30"))
ROUTER_EPOCHS = int(os.environ.get("DARPAN_ROUTER_EPOCHS", "20"))
ROUTER_SIZE = int(os.environ.get("DARPAN_ROUTER_SIZE", "320"))
# Tasks to train, comma separated. The orientation and quality models are done (see
# benchmarks/results/kaggle-run.json); the router needs the new screenshot classes.
TASKS = set(os.environ.get("DARPAN_TASKS", "router").split(","))
PAGES_PER_SOURCE = 2500  # RVL-CDIP pages for orientation and quality
PAGES_PER_CLASS = 800  # per router class and split
CACHE = Path("/kaggle/temp/cache")  # decoded RVL-CDIP pages, shared by both router runs


def sh(*cmd: str, cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def find_optional(name: str) -> Path | None:
    """A mounted dataset folder called ``name``. Kaggle mounts datasets at /kaggle/input/<name>
    or, in newer images, deeper (for example /kaggle/input/datasets/<owner>/<name>)."""
    root = Path("/kaggle/input")
    for depth in ("*", "*/*", "*/*/*"):
        for hit in sorted(root.glob(depth)):
            if hit.is_dir() and hit.name == name:
                return hit
    return None


def find(name: str) -> Path:
    hit = find_optional(name)
    if hit is None:
        tree = sorted(
            str(p.relative_to("/kaggle/input")) for p in Path("/kaggle/input").glob("*/*")
        )
        raise SystemExit(f"dataset {name!r} not attached; /kaggle/input has {tree}")
    return hit


def main() -> None:
    print(
        "/kaggle/input:",
        sorted(str(p.relative_to("/kaggle/input")) for p in Path("/kaggle/input").glob("*/*")),
    )
    repo = WORK / "repo"
    snapshot = find_optional("darpan-src")
    if snapshot is not None:
        shutil.copytree(snapshot, repo)  # input is read-only; pip needs a writable tree
    else:
        sh("git", "clone", "--depth", "1", "--branch", BRANCH, REPO, str(repo))
    # Install only what training imports. The ml package is installed without dependencies
    # because its `darpan` requirement is a uv workspace source that pip would resolve from PyPI.
    sh(sys.executable, "-m", "pip", "install", "-q", "-e", str(repo / "packages" / "darpan"))
    sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo / "ml"))
    sh(
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "timm",
        "onnx",
        "onnxruntime",
        "typer",
        "pyyaml",
    )

    processed = find("darpan-processed")
    rvl = find("rvl-cdip-small") / "data"
    print("processed:", sorted(p.name for p in processed.iterdir()))
    print("rvl-cdip classes:", sorted(p.name for p in rvl.iterdir()))

    common = ["--data", str(processed), "--device", "cuda"]
    cap = ["--per-root", str(PAGES_PER_SOURCE)]
    for task in ("orientation", "quality"):
        if task in TASKS:
            sh(
                "darpan-train",
                task,
                *common,
                "--extra",
                str(rvl),
                *cap,
                "--out",
                str(OUT / task),
                "--epochs",
                str(EPOCHS),
                "--batch-size",
                "128",
            )

    if "router" in TASKS:
        # Decode the large TIFF pages once, in parallel; both router runs then read small PNGs.
        cache = CACHE / rvl.name  # same folder name, so every page keeps its split
        sh(
            "darpan-train",
            "cache",
            "--extra",
            str(rvl),
            "--out",
            str(cache),
            "--per-class",
            str(PAGES_PER_CLASS),
            "--workers",
            "4",
        )
        router = [
            *common,
            "--extra",
            str(cache),
            "--per-class",
            str(PAGES_PER_CLASS),
            "--epochs",
            str(ROUTER_EPOCHS),
            "--size",
            str(ROUTER_SIZE),
            "--batch-size",
            "64",
        ]
        # (a) two classes held out: measures out-of-distribution detection
        sh(
            "darpan-train",
            "router",
            *router,
            "--out",
            str(OUT / "router-ood-eval"),
            "--ood-class",
            "resume",
            "--ood-class",
            "file_folder",
        )
        # (b) every class: the model to ship
        sh("darpan-train", "router", *router, "--out", str(OUT / "router"))

    sh("rm", "-rf", str(repo))  # keep /kaggle/working to the models only
    print("done:", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
