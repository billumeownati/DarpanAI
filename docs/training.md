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

Your laptop GPU (4 GB) is too small for the router and the larger runs; Kaggle gives a free T4.

1. Create an API token at kaggle.com (Settings, API) and save it as `~/.kaggle/kaggle.json`
   yourself. The tools here never see it.
2. Publish the processed data as a private Kaggle Dataset (`data/processed` after
   `dvc repro data`).
3. In a notebook with GPU on:

   ```bash
   git clone https://github.com/billumeownati/DarpanAI && cd DarpanAI
   pip install -e packages/darpan -e "ml[train]"
   darpan-train orientation --data /kaggle/input/darpan-processed --out /kaggle/working/models --epochs 30 --device cuda
   ```

4. Download `/kaggle/working/models`, run `darpan-bench preprocess`, and publish the weights
   with a model card to the Hub.
