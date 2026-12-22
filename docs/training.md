# Training

Training code lives in `ml/src/darpan_ml/vision` and is run with `darpan-train`. The same
commands run on a laptop CPU (smoke runs) and on Kaggle (full runs); only the data and the
epoch count change.

```bash
uv run darpan-train orientation --out models --epochs 15   # M1a: 0/90/180/270
uv run darpan-train quality     --out models --epochs 15   # M1b: patch quality regressor
uv run darpan-train router      --out models --ood-class memo --ood-class resume  # M2
uv run darpan-bench preprocess --models models              # evaluate against baselines
```

Each run writes `<name>.onnx`, a `<name>.json` sidecar (labels, input size, temperature,
OOD threshold) and `<name>.metrics.json`. The `models/` folder is git-ignored: weights go to
the Hugging Face Hub, not to Git.

## What is trained, and how it is kept honest

| Model | Architecture | Labels | Evaluation |
|---|---|---|---|
| Orientation | MobileNetV3-Small, 224 px squash | free: rotate upright pages by 0/90/180/270 | accuracy on held-out pages; ECE before and after temperature scaling |
| Quality | MobileNetV3-Small on native-resolution 224 px patches | `1 - max severity` of synthetic degradations | Spearman against that label; separately, how much OCR recall each degradation destroys |
| Router | EfficientNet-B0 | folder per class | accuracy, macro-F1, ECE, OOD AUROC |

- Pages are split train/val/test by a hash of the file name, so all rotations and degradations
  of one page land in the same split. Temperature is fitted on the validation split only.
- `darpan.onnx_classifier.preprocess` is the one input pipeline, imported by training and by
  inference.
- Orientation labels are only free if source pages are upright. The defaults (FUNSD, CORD,
  DocLayNet, darpan-synth) are; check anything added with `--extra`.

## Running on Kaggle

The 4 GB laptop GPU is too small for the router and larger runs, so full training runs as a
private Kaggle script kernel (`ml/kaggle/train_m1.py`, metadata in `kernel-metadata.json`) on a
free GPU. It trains orientation, quality, a router with two classes held out (to measure OOD
detection) and a router on every class.

| Kaggle dataset | Content |
|---|---|
| `debayankhan/darpan-processed` (private) | `data/processed` after `dvc repro data`, with a README stating each source's license; FUNSD is research-only, so keep it private |
| `uditamin/rvl-cdip-small` (public mirror) | RVL-CDIP pages, one folder per class; used for 16 router classes and as extra real scans for orientation and quality |
| `debayankhan/darpan-src` (private) | snapshot of `packages/darpan` and `ml`, so a run uses exactly the code you tested; without it the kernel clones the repository |

Credentials: the Kaggle CLI 2.x reads a new-style token from `~/.kaggle/access_token` (or the
`KAGGLE_API_TOKEN` variable); it does not accept it from `kaggle.json`.

```bash
uv run --with kaggle kaggle datasets version -p <staging dir> -m "message" -r zip   # refresh data
cd ml/kaggle && uv run --with kaggle kaggle kernels push -p .                        # start a run
uv run --with kaggle kaggle kernels status debayankhan/darpan-train-m1
uv run --with kaggle kaggle kernels output debayankhan/darpan-train-m1 -p models     # download
```

The kernel trains the tasks in `DARPAN_TASKS` (default `router`; use `orientation,quality,router`
for a full rerun), and `DARPAN_ROUTER_SIZE` / `DARPAN_ROUTER_EPOCHS` set the router's input size and
epochs.

Then run `darpan-bench preprocess --models models/orientation` and publish the weights with a
model card to the Hugging Face Hub.

## First full run (Kaggle GPU, 2026-12-21)

Raw numbers: `benchmarks/results/kaggle-run.json`. Trained on the repository's own pages plus up
to 2,500 RVL-CDIP pages per split for orientation and quality, and up to 500 RVL-CDIP pages per
class and split for the router; 30 epochs for M1 and 12 for the router. Test pages are held out
by file hash.

| Model | Result on held-out pages | Target | Verdict |
|---|---|---|---|
| Orientation | 96.2% accuracy over 2,703 pages x 4 rotations (RVL-CDIP scans 96.0%, DocLayNet 99.4%, FUNSD and synthetic 100%, CORD 96.4%); ECE 0.9% after temperature scaling; 3.1 ms on CPU | at least 99%, under 10 ms | **accuracy below target**, speed met |
| Quality | Spearman 0.94 against the synthetic label, MAE 0.07; 3.2 ms per patch | none (proxy label) | works on its proxy; see the note on label validity in [preprocessing](preprocessing.md) |
| Router, first run (18 of 25 classes) | 80.6% accuracy, macro-F1 82.2, ECE 2.5% over 8,135 pages; 16 ms on CPU | accuracy at least 90%, ECE under 3% | **accuracy below target**, calibration met |
| Router OOD, first run (resume and file_folder held out) | energy AUROC 0.79; at the threshold 15.6% of the unseen classes are rejected and 4.4% of known pages | AUROC reported | weak: unseen document types are mostly accepted |

What is missing, and why:

- **Orientation:** RVL-CDIP scans are the weak spot (96.0%); more scan data and epochs, or a
  larger input size, are the first things to try.
- The weights are not published yet: they need a model card that states the training data and
  its license terms (see [router](router.md)).

## Router retrain with all 25 classes (Kaggle GPU, kernel version 3)

Raw numbers: `benchmarks/results/kaggle-run.json` (`router`, `router_ood_eval`; the first run is
kept as `router_v1_*`). Changes from the first run: the seven synthetic screenshot classes
(300 pages each), 320 px inputs instead of 224, up to 800 RVL-CDIP pages per class and split
instead of 500, and 20 epochs instead of 12. Orientation and quality were not retrained.

| | First run | Retrain |
|---|---|---|
| Classes | 18 | 25 |
| Test pages | 8,135 | 10,160 |
| Accuracy | 80.6% | **85.7%** (target 90%: still below) |
| Macro-F1 | 82.2 | 90.3 |
| ECE after temperature scaling | 2.5% | 2.2% (target under 3%: met) |
| OOD energy AUROC (resume and file_folder held out) | 0.79 | 0.87 |
| Unseen-class pages rejected / known pages rejected | 15.6% / 4.4% | 31.3% / 4.5% |
| CPU latency | 16 ms | 19.5 ms |

Reading the numbers:

- Macro-F1 (90.3) is above accuracy (85.7) because the seven synthetic classes are easy and
  small, while the 16 RVL-CDIP classes, which dominate the pages, are harder. The synthetic
  classes inflate macro-F1; this is not evidence about real screenshots, which have not been
  tested yet.
- The document classes still hold the router below 90%. Classes that differ by content more than
  layout (letter, memo, email, specification, report types) are the likely confusions; a
  per-class confusion table is not recorded yet.
- Unseen document types are still mostly accepted (68.7% pass the threshold), better than before
  but not good.
- The run spent about three of its 4.6 hours loading and downsizing the TIFF pages before
  training; caching the decoded subset in a dataset would cut a rerun sharply.

Next levers: the image-plus-OCR-text ablation (content words separate the confused classes),
more RVL-CDIP pages per class, and a real-screenshot test set for the screenshot classes.

## Router retrain with real screen samples (Kaggle kernel version 4)

Raw numbers: `benchmarks/results/kaggle-run.json` (`router`, `router_ood_eval`; the previous run
is kept as `router_v3*`). Change from kernel version 3: the 796 `ext-screens` real screenshots,
and RVL-CDIP pages decoded once into a PNG cache.

| | Value |
|---|---|
| Train / test pages | 15,285 / 6,146 |
| Accuracy | 86.2% (target 90%) |
| Macro-F1 | 89.9 |
| ECE after temperature scaling | 2.3% |
| OOD energy AUROC | 0.89 |
| Unseen-class pages rejected / known pages rejected | 37.0% / 5.0% |
| CPU latency | 18.8 ms |
| Real-screenshot test set | 24.4% (was 22.0%) |

- Caching the 27,099 pages took about 11 minutes.
- **These test pages are not the ones version 3 was tested on.** The first cache renamed pages,
  and the split is hashed from the file name, so RVL-CDIP pages were reassigned and fewer were
  used (6,146 test pages against 10,160). Splits stay disjoint within the run. The cache now
  keeps each page's split; the next run restores the version 3 split.
