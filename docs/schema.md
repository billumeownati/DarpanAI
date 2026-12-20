# DarpanDoc schema

DarpanDoc is the canonical output of the pipeline. It is versioned with semver; the current
version is printed by `darpan --version`, and the JSON Schema is available from the CLI:

```bash
uv run darpan schema > darpandoc.schema.json
```

## Structure

```
DarpanDoc
├── source          filename, sha256, media type, size
├── pages[]         index, width, height, rotation
│   └── regions[]   type, bbox, conf, model_ver
│       └── lines[] → words[]   text, bbox, conf, script
├── tables[]        cells with row/column spans
├── entities[]      field, value, normalized, conf, evidence region ids, grounded
├── pii[]           type, bbox, conf, action (keep/redact)
├── forensics       tamper heatmap ref, signals, risk score
├── classification  label, conf, ood_score
├── quality
└── provenance      pipeline version, stage timings, model ids
```

Coordinates are pixels in the normalized page image with the origin at the top left.
Unknown fields are rejected, so consumers can rely on the contract.
