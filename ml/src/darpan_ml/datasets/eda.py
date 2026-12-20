"""Exploratory data analysis: stats and figures from ``data/processed`` into a Markdown report.

Everything in the report is computed, so regenerating it after a data change keeps the
numbers honest: ``uv run darpan-data eda``.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DPI = 110


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def _bar(counts: Counter[str], title: str, path: Path, top: int = 20) -> None:
    items = counts.most_common(top)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(items) + 1.2))
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color="#3b6ea8")
    ax.set_title(title)
    ax.set_xlabel("count")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _hist(series: dict[str, list[float]], title: str, xlabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, values in series.items():
        if values:
            ax.hist(values, bins=30, alpha=0.55, label=f"{name} (n={len(values)})", density=True)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def _q(values: list[float]) -> str:
    if not values:
        return "n/a"
    s = sorted(values)
    return f"min {s[0]:.0f} / median {statistics.median(s):.0f} / max {s[-1]:.0f}"


def _doclaynet(d: Path, fig: Path, rel: str) -> tuple[list[str], dict[str, list[float]]]:
    coco = json.loads((d / "annotations.json").read_text("utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    sizes = {i["id"]: (i["width"], i["height"]) for i in coco["images"]}
    per_class = Counter(names[a["category_id"]] for a in coco["annotations"])
    per_doc = Counter(i["doc_category"] for i in coco["images"])
    per_image = Counter(a["image_id"] for a in coco["annotations"])
    rel_area: dict[str, list[float]] = {}
    for a in coco["annotations"]:
        w, h = sizes[a["image_id"]]
        rel_area.setdefault(names[a["category_id"]], []).append(
            a["bbox"][2] * a["bbox"][3] / (w * h)
        )
    _bar(per_class, "DocLayNet sample: annotations per class", fig / "doclaynet_classes.png")
    _bar(per_doc, "DocLayNet sample: pages per document category", fig / "doclaynet_doc_cats.png")

    fig_, ax = plt.subplots(figsize=(7, 4))
    order = sorted(rel_area, key=lambda k: statistics.median(rel_area[k]))
    ax.boxplot([rel_area[k] for k in order], vert=False, tick_labels=order, showfliers=False)
    ax.set_xlabel("box area / page area")
    ax.set_title("DocLayNet sample: relative box area by class")
    fig_.tight_layout()
    fig_.savefig(fig / "doclaynet_rel_area.png", dpi=DPI)
    plt.close(fig_)

    most, least = per_class.most_common()[0], per_class.most_common()[-1]
    n_ann = sum(per_class.values())
    lines = [
        "## DocLayNet (layout)",
        "",
        f"{len(coco['images'])} pages, {n_ann} annotations "
        f"({n_ann / len(coco['images']):.1f} per page; {_q(list(per_image.values()))}).",
        f"Page sizes seen: {sorted({s for s in sizes.values()})}.",
        "",
        f"- Most frequent class: **{most[0]}** ({most[1]}, {most[1] / n_ann:.0%}); rarest: "
        f"**{least[0]}** ({least[1]}, {least[1] / n_ann:.1%}). Imbalance ratio "
        f"{most[1] / max(least[1], 1):.0f}:1, so mAP per class and class-aware sampling matter.",
        f"- Document categories in the sample: {dict(per_doc.most_common())}.",
        "",
        f"![class counts]({rel}/doclaynet_classes.png)",
        f"![document categories]({rel}/doclaynet_doc_cats.png)",
        f"![relative area]({rel}/doclaynet_rel_area.png)",
        "",
    ]
    return lines, {}


def _kie(d: Path, name: str, fig: Path, rel: str, strip_bio: bool) -> tuple[list[str], list[float]]:
    recs = _jsonl(d / "records.jsonl")
    labels: Counter[str] = Counter()
    for r in recs:
        for lab in r["labels"]:
            labels[lab[2:] if strip_bio and lab[:2] in {"B-", "I-"} else lab] += 1
    words = [float(len(r["words"])) for r in recs]
    labeled = [float(sum(1 for lab in r["labels"] if lab != "O")) for r in recs]
    total = sum(labels.values())
    _bar(labels, f"{name}: words per label", fig / f"{name.lower()}_labels.png")
    o_share = labels.get("O", 0) / total if total else 0.0
    lines = [
        f"## {name} (KIE)",
        "",
        f"{len(recs)} documents, {total} words ({_q(words)} words per document). "
        f"Image sizes: {_q([float(r['width']) for r in recs])} px wide.",
        "",
        f"- {len(labels)} distinct word labels."
        + (
            f" `O` (no entity) is {o_share:.0%} of words, so use entity-level F1, not accuracy."
            if o_share
            else ""
        ),
        "",
        f"![{name} labels]({rel}/{name.lower()}_labels.png)",
        "",
    ]
    return lines, labeled


def _synth(d: Path, kind: str, fig: Path, rel: str) -> tuple[list[str], list[float]]:
    docs = [json.loads(p.read_text("utf-8")) for p in sorted((d / "labels").glob("*.json"))]
    fields: Counter[str] = Counter()
    words: list[float] = []
    labeled: list[float] = []
    for doc in docs:
        fields.update(e["field"] for e in doc["entities"])
        evidence = {i for e in doc["entities"] for i in e["evidence"]}
        counts = {
            r["id"]: sum(len(line["words"]) for line in r["lines"])
            for r in doc["pages"][0]["regions"]
        }
        words.append(float(sum(counts.values())))
        labeled.append(float(sum(n for rid, n in counts.items() if rid in evidence)))
    heights = [float(doc["pages"][0]["height"]) for doc in docs]
    _bar(fields, f"darpan-synth {kind}: entities per field", fig / f"synth_{kind}_fields.png")
    lines = [
        f"## darpan-synth: {kind}",
        "",
        f"{len(docs)} samples ({_q(words)} words per sample; image height {_q(heights)} px). "
        "Labels are DOM-derived, so boxes are exact by construction.",
        "",
        f"![{kind} fields]({rel}/synth_{kind}_fields.png)",
        "",
    ]
    return lines, labeled


def run_eda(processed: Path, out_md: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    rel = fig_dir.relative_to(out_md.parent).as_posix()
    manifest = [json.loads(p.read_text("utf-8")) for p in sorted(processed.glob("*/summary.json"))]

    out = [
        "# Exploratory data analysis",
        "",
        "<!-- Generated by `uv run darpan-data eda`. Do not edit by hand. -->",
        "",
        "Statistics below are computed from the bounded samples in `data/processed` "
        "(see `params.yaml`), not from the full datasets. Conclusions about the full data "
        "should be re-checked on full runs.",
        "",
        "| Dataset | Split | Samples | License | Restriction |",
        "|---|---|---|---|---|",
        *[
            f"| {m['id']} | {m['split']} | {m['count']} | {m['license']} | {m['restriction']} |"
            for m in manifest
        ],
        "",
    ]
    words: dict[str, list[float]] = {}
    present = {m["id"] for m in manifest}
    if "doclaynet" in present:
        lines, _ = _doclaynet(processed / "doclaynet", fig_dir, rel)
        out += lines
    for ds, label, bio in (("cord", "CORD", False), ("funsd", "FUNSD", True)):
        if ds in present:
            lines, w = _kie(processed / ds, label, fig_dir, rel, bio)
            out += lines
            words[label] = w
    for kind in ("receipt", "chat"):
        if f"synth-{kind}" in present:
            lines, w = _synth(processed / f"synth-{kind}", kind, fig_dir, rel)
            out += lines
            words[f"synth {kind}"] = w
    if len(words) > 1:
        _hist(words, "Labeled words per document", "labeled words", fig_dir / "words_per_doc.png")
        out += [
            "## Real vs. synthetic",
            "",
            "Labeled words per document (words that belong to an entity; CORD's `valid_line` "
            "lists only such words, FUNSD's `O` words are excluded, and synthetic words are "
            "those inside entity regions). Synthetic receipts should overlap CORD receipts "
            "before they are used to train a receipt model; a large gap means the templates "
            "need more variety.",
            "",
            f"![words per document]({rel}/words_per_doc.png)",
            "",
        ]
        if words.get("CORD") and words.get("synth receipt"):
            cord_med = statistics.median(words["CORD"])
            synth_med = statistics.median(words["synth receipt"])
            out += [
                f"Median labeled words: CORD **{cord_med:.0f}**, synthetic receipts "
                f"**{synth_med:.0f}** ({synth_med / cord_med:.1f}x).",
                "",
            ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(out), encoding="utf-8", newline="\n")
