# DarpanAI

**दर्पण (Darpan) means "mirror".** DarpanAI reflects any document or screenshot back as faithful,
structured and verifiable data.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-early%20development-orange)

DarpanAI is an end-to-end AI/ML platform for intelligent analysis of documents and screenshots.
It classifies and reads a file, extracts its contents, and makes them searchable.
It also protects private data and checks the file for tampering. Every output comes with a
calibrated confidence score and the evidence region it came from.

## Planned capabilities

- **Understand any input.** PDFs, scans, phone photos and screenshots (chats, apps, web pages, dashboards).
- **Layout, OCR and tables.** Region detection, reading order and table structure, with exports to JSON, Markdown, CSV and HTML.
- **Key information extraction.** Schema-driven fields for receipts, invoices and forms, each with an evidence box.
- **Grounded Q&A.** Ask questions across your documents and get answers that cite the exact page and region.
- **Trust layer.** Calibrated confidence and a grounding check against hallucinated values. Uncertain fields go to human review.
- **Privacy shield.** Detects PII, including Indian identifiers, and redacts it in one click.
- **Tamper forensics.** Localizes edited regions in documents and screenshots.
- **Multilingual.** English first, with Hindi and Bengali support.

## Tech stack

Python · PyTorch · Hugging Face Transformers · ONNX Runtime · FastAPI · Next.js · Postgres · Qdrant · MLflow · DVC · Docker

## Status

The project is in early development. In place so far: the DarpanDoc schema, the pipeline `Stage`
protocol, a CLI stub, a health-check API, a DVC data pipeline with a dataset and license registry,
and darpan-synth, a synthetic data engine for receipts and chat screenshots. The pipeline stages,
benchmarks and a live demo will be added here as the components land.

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run darpan --version
uv run darpan parse path/to/file.png      # baseline pipeline: OCR, layout, receipt fields -> DarpanDoc JSON
uv run darpan parse report.pdf -f md        # Markdown
uv run darpan-bench run                     # baseline evaluation (writes docs/baselines.md)
uv run darpan-train orientation --out models  # train a model (see docs/training.md)
uv run darpan-bench preprocess --models models # orientation and quality results
uv run playwright install chromium        # once, for darpan-synth
uv run dvc repro data                     # fetch sample data and generate synthetic data
docker compose up --build                 # api on :8000, plus postgres and redis
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.

## License

Released under the [MIT License](LICENSE). Third-party models and datasets keep their own licenses.
These will be documented with each component.
