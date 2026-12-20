# Baseline pipeline

The baseline is built from off-the-shelf parts and one rule set. It is the reference that every
trained component must beat; see [Baseline results](baselines.md) for the numbers.

```
file ─► ingest ─► ocr ─► layout (optional) ─► assemble ─► kie_rules ─► DarpanDoc
```

| Stage | What it does | Component |
|---|---|---|
| `ingest` | Detects the file type from magic bytes, rasterizes PDFs (no JavaScript), applies EXIF rotation, caps pages (50) and pixels (50 M) | pypdfium2, Pillow |
| `ocr` | Text lines and word boxes | RapidOCR (PP-OCR models, ONNX Runtime, CPU) |
| `layout` | Typed regions in the 11 DocLayNet classes; other Heron classes are dropped | `docling-project/docling-layout-heron` (RT-DETRv2, PyTorch) |
| `assemble` | Each OCR line joins the smallest region containing its centre; unmatched lines become their own `text` region; regions are ordered top-to-bottom, left-to-right | rules |
| `kie_rules` | Receipt fields: merchant, date, subtotal, tax, total, each with an evidence region | regex and row geometry |

Entity confidences from `kie_rules` are the mean OCR confidence of the evidence line. They are
not calibrated probabilities.

## Use it

```bash
uv run darpan parse receipt.png                  # DarpanDoc JSON
uv run darpan parse report.pdf --format md       # Markdown
uv run darpan parse receipt.png --no-layout      # skip the layout model (faster, no PyTorch)
```

```python
from darpan.pipeline import BaselinePipeline

pipeline = BaselinePipeline(layout=False)  # engines load lazily and are reused
doc = pipeline.parse_path(path)  # or parse_bytes(data, filename)
```

## Install extras

The core package stays light. `pip install "darpan[baseline]"` adds ingest and OCR;
`darpan[layout]` adds PyTorch and transformers for the layout stage. In this repository
`uv sync` installs both (CPU-only PyTorch on Linux).

## Models and licenses

| Model | License | How verified |
|---|---|---|
| RapidOCR 3.x (PP-OCR detection and recognition) | Apache-2.0 | Package metadata on PyPI; weights are PaddleOCR's, not separately checked |
| docling-layout-heron | Apache-2.0 | Model card metadata on the Hugging Face Hub |

Both permit use in MIT-licensed code. Re-check before a release, as with
[data licenses](data-licenses.md).

## Known limits

- Reading order is a raw sort, not a learned or XY-cut order.
- Tables are regions with plain text; cell structure arrives with table recognition.
- OCR joins some adjacent words and treats rotated text as its bounding box.
- The receipt rules assume day-first numeric dates and one total per document.
