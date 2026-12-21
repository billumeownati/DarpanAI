# Contributing to DarpanAI

Thanks for your interest. The project is in early development, so please open an issue to
discuss a change before starting larger work.

## Setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and Docker (optional, for the compose stack).

```bash
uv sync
uv run playwright install chromium   # for the darpan-synth tests
uv run pre-commit install
```

## Checks

CI runs the same commands. Please run them before opening a pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest                  # -m 'not models and not slow' skips model downloads and the tiny training run
```

Data work uses DVC; see [docs/data.md](docs/data.md). After editing
`ml/src/darpan_ml/datasets/registry.yaml`, run `uv run darpan-data licenses` and commit the
updated `docs/data-licenses.md`.

## Guidelines

- Keep pull requests focused, and add or update tests with the change.
- Type annotations are required; `mypy --strict` must pass.
- Mind licenses: the repository is MIT, so do not add AGPL or non-commercial code or weights
  to shipped components. Datasets and models keep their own licenses and must be documented.
- Do not commit datasets, model weights, secrets or personal documents.

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
