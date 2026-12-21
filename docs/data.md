# Data

DarpanAI's data pipeline is a [DVC](https://dvc.org) pipeline defined in `dvc.yaml`, with all
knobs in `params.yaml`. Raw datasets are streamed from the Hugging Face Hub; only a bounded
sample is downloaded and converted. Large data is never committed to git.

## Reproduce

```bash
uv sync
uv run playwright install chromium     # needed by darpan-synth
uv run dvc repro data                   # fetch + convert + synthesize + manifest
uv run darpan-data eda                  # regenerate the EDA report
```

| Stage | Command | Output |
|---|---|---|
| `fetch@funsd`, `fetch@cord`, `fetch@doclaynet` | `darpan-data fetch` | `data/processed/<id>/` (`records.jsonl` or COCO `annotations.json`, `images/`, `summary.json`) |
| `synth@<kind>` for receipt, chat and seven more screenshot classes | `darpan-synth generate` | `data/processed/synth-<kind>/` (`images/`, `labels/*.json`, `index.jsonl`) |
| `data` | `darpan-data manifest` | `data/manifest.json` |

Sample sizes are set in `params.yaml`. Raise `limit` (0 means all rows) for full runs, which
belong on Kaggle rather than a laptop.

## Formats

- **Layout** (DocLayNet): COCO detection files with the 11 DocLayNet classes.
- **KIE** (FUNSD, CORD): JSON Lines of `KieRecord` (words, boxes, one label per word, optional
  document-level `fields`).
- **Synthetic**: each image has a [DarpanDoc](schema.md) JSON label with exact word, line and
  region boxes plus entities, so the same schema serves ground truth and predictions.

## darpan-synth

Jinja templates are rendered in headless Chromium (Playwright). Templates wrap each word in a
span and mark layout blocks with `data-region`, `data-type` and `data-field`, so boxes come
straight from the DOM and need no annotation. Generation is deterministic for a given seed.

```bash
uv run darpan-synth generate receipt --out data/processed/synth-receipt --count 100 --seed 0
uv run darpan-synth generate chat --out data/processed/synth-chat --count 100 --seed 0
uv run darpan-synth generate web_page --out data/processed/synth-web_page --count 100 --seed 0
```

Templates are generic and non-branded. Kinds: `receipt`, `chat`, and the seven screenshot classes
the router needs: `web_page`, `mobile_app`, `code_ide`, `dashboard_chart`,
`payment_confirmation`, `dialog_error`, `spreadsheet`. Each has several skins or layouts chosen
by the seeded RNG (for example a web page is an article, a shop or a landing page; a dialog is
a Windows-style box, a Mac-style alert, a 404 page or a toast), in light and dark themes.

Limits to keep in mind: text is English from fixed word lists, so prose is meaningless; charts
are HTML and CSS (axis labels are exact words, the bars themselves are not labelled);
a router trained on these classes has seen one generator's idea of a screenshot, and the
[real-screenshot check](router.md#real-screenshot-check) shows a large domain gap (22% accuracy on
real screens). The payment
screens carry entity labels (amount, payee, UPI ID, transaction ID, date, status) for the
payment verifier in Phase 9; tamper edits, tables and Hindi/Bengali come later.

## Open screenshot samples (router training)

The synthetic screenshot classes do not transfer to real screens (see the
[real-screenshot check](router.md#real-screenshot-check)), so the router also trains on samples of
open real-screenshot datasets, chosen after reading each license (see
[Data licenses](data-licenses.md)). Rico and WebUI are research-access agreements and are not used.

| Source | License | Used for | Sample |
|---|---|---|---|
| GUI-Odyssey | CC-BY-4.0 | `mobile_app` (real Android screens, 201 apps) | 300 |
| OSWorld-Auth (val and sample) | CC-BY-4.0 | `spreadsheet` (LibreOffice Calc), `code_ide` (VS Code), `web_page` (Chrome) | 200 / 100 / 196 |
| DeskForge-1M (one shard) | MIT | not used: busy multi-window desktops, so the largest window is a weak label | 0 |

```bash
# download samples to data/external (git-ignored), then map them onto router classes
uv run darpan-train external --odyssey data/external/GUI-Odyssey \
  --osworld data/external/OSWorld-Auth/x --osworld data/external/OSWorld-Auth/val
```

The output is `data/processed/ext-screens/<class>/*.png` (long side 1,024 px) with a
`manifest.json` that records the source, license and origin of every image. The router trainer
picks the folder up automatically. Limits: the three real-desktop classes come from one Ubuntu
VM with one theme, so they add real pixels but little variety; frames from one trajectory are
near duplicates (at most four per trajectory are kept), which makes the held-out test slightly
optimistic. The real-screenshot test set stays test-only and is the number that matters. App
interfaces in these screenshots remain their owners' content, which the model card must say.

## Licenses

See [Data licenses](data-licenses.md), generated from the registry in
`ml/src/darpan_ml/datasets/registry.yaml`. Every entry records how the license was verified;
anything not confirmed from the dataset's own page is treated as research-only. The
[EDA report](eda.md) summarizes the fetched and synthetic samples.

## Remote storage

No DVC remote is configured yet, so `dvc pull` has nothing to fetch and data is rebuilt locally
with `dvc repro`. Once a remote exists (for example a DagsHub or Google Drive bucket):
`dvc remote add -d storage <url>` and `dvc push`.
