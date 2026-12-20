"""Download a bounded sample of a registered dataset and convert it.

Datasets are streamed from the Hugging Face Hub, so only the rows that are consumed are
downloaded. Output goes to ``out_dir`` and a ``summary.json`` records provenance.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi

from darpan_ml.datasets import convert
from darpan_ml.datasets.registry import DatasetSpec, get_spec

SHUFFLE_BUFFER = 500


def _stream(
    repo: str, split: str, limit: int, seed: int, shuffle: bool
) -> tuple[Iterable[dict[str, Any]], Any]:
    ds = load_dataset(repo, split=split, streaming=True)
    features = ds.features
    if shuffle:
        ds = ds.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)
    if limit > 0:
        ds = ds.take(limit)
    return ds, features


def _fetch_funsd(spec: DatasetSpec, out_dir: Path, split: str, limit: int, seed: int) -> int:
    assert spec.hf_repo
    rows, features = _stream(spec.hf_repo, split, limit, seed, shuffle=False)
    names = features["ner_tags"].feature.names
    records = convert.convert_funsd(rows, out_dir, names)
    return convert.write_jsonl(records, out_dir / "records.jsonl")


def _fetch_cord(spec: DatasetSpec, out_dir: Path, split: str, limit: int, seed: int) -> int:
    assert spec.hf_repo
    rows, _ = _stream(spec.hf_repo, split, limit, seed, shuffle=False)
    records = convert.convert_cord(rows, out_dir)
    return convert.write_jsonl(records, out_dir / "records.jsonl")


def _fetch_doclaynet(spec: DatasetSpec, out_dir: Path, split: str, limit: int, seed: int) -> int:
    assert spec.hf_repo
    rows, _ = _stream(spec.hf_repo, split, limit, seed, shuffle=True)
    coco = convert.convert_doclaynet(rows, out_dir)
    convert.write_json(coco, out_dir / "annotations.json")
    return len(coco["images"])


_FETCHERS: dict[str, Callable[[DatasetSpec, Path, str, int, int], int]] = {
    "funsd": _fetch_funsd,
    "cord": _fetch_cord,
    "doclaynet": _fetch_doclaynet,
}


def fetch(dataset_id: str, out_dir: Path, split: str, limit: int, seed: int = 0) -> dict[str, Any]:
    """Fetch and convert ``limit`` rows (0 = all) of ``split``; returns the summary."""
    spec = get_spec(dataset_id)
    if dataset_id not in _FETCHERS:
        msg = f"no fetcher implemented for {dataset_id!r}; supported: {sorted(_FETCHERS)}"
        raise ValueError(msg)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = _FETCHERS[dataset_id](spec, out_dir, split, limit, seed)
    assert spec.hf_repo
    summary = {
        "id": dataset_id,
        "hf_repo": spec.hf_repo,
        "revision": HfApi().dataset_info(spec.hf_repo).sha,
        "split": split,
        "limit": limit,
        "seed": seed,
        "count": count,
        "license": spec.license,
        "restriction": spec.restriction.value,
    }
    convert.write_json(summary, out_dir / "summary.json")
    return summary
