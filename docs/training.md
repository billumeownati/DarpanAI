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
| Router (18 of 25 classes) | 80.6% accuracy, macro-F1 82.2, ECE 2.5% over 8,135 pages; 16 ms on CPU | accuracy at least 90%, ECE under 3% | **accuracy below target**, calibration met |
| Router OOD (resume and file_folder held out) | energy AUROC 0.79; at the threshold 15.6% of the unseen classes are rejected and 4.4% of known pages | AUROC reported | weak: unseen document types are mostly accepted |

What is missing, and why:

- **Router classes:** only 18 of 25 have data. The seven screenshot classes other than chat
  (web_page, mobile_app, code_ide, dashboard_chart, payment_confirmation, dialog_error,
  spreadsheet) have no data yet, so the router cannot output them.
- **Router accuracy:** a 500-page-per-class subset, 224 px inputs (text is unreadable at that
  size, so classes that differ in content rather than layout blur together) and 12 epochs. The
  reference models reach about 92.7% on the full dataset with larger inputs. More pages, a
  larger input size and the image-plus-OCR-text ablation are the planned levers.
- **Orientation:** RVL-CDIP scans are the weak spot (96.0%); more scan data and epochs, or a
  larger input size, are the first things to try.
- The weights are not published yet: they need a model card that states the training data and
  its license terms (see [router](router.md)).
