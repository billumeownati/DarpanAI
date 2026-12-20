# ml

Data engineering and training code (workspace member `darpan-ml`).

- `src/darpan_ml/datasets/`: dataset and license registry (`registry.yaml`, the source of `docs/data-licenses.md`), downloaders, converters (`darpan-data` CLI).
- `src/darpan_ml/synth/`: darpan-synth, the synthetic data engine (`darpan-synth` CLI).
- `kaggle/`: thin Kaggle kernel wrappers. Training runs on Kaggle, not locally.
- `notebooks/`: EDA only.
