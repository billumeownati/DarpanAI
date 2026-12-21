# Router and taxonomy

The router decides which extractors an input deserves. It is a 25-class image classifier with
an `unknown` outcome from out-of-distribution (OOD) detection. The label space and routing
table live in `packages/darpan/src/darpan/taxonomy.py`.

## Classes

| Group | Classes |
|---|---|
| Documents (RVL-CDIP, label ids 0-15) | letter, form, email, handwritten, advertisement, scientific_report, scientific_publication, specification, file_folder, news_article, budget, invoice, presentation, questionnaire, resume, memo |
| Receipts | receipt |
| Screenshots | chat, web_page, mobile_app, code_ide, dashboard_chart, payment_confirmation, dialog_error, spreadsheet |
| Not trained | unknown (output when OOD detection rejects the input) |

`receipt` is an addition to the planned 24 classes: the receipt field rules are the first
extractor, and RVL-CDIP has no receipt class to route to it.

## Routing

| Extractors | Classes |
|---|---|
| `ocr`, `layout` | the 16 document classes (`handwritten`: `ocr` only) |
| `ocr`, `layout`, `receipt_kie` | invoice |
| `ocr`, `receipt_kie` | receipt |
| `ocr`, `ui` | the screenshot classes (UI-element path arrives in Phase 8) |
| `ocr`, `ui`, `receipt_kie` | payment_confirmation |
| `ocr` | unknown |

With a router in the pipeline, `kie_rules` runs only for classes whose route includes
`receipt_kie`; without one, every input is treated as a possible receipt (the Phase 2 baseline).

## How the router is judged

- Accuracy and macro-F1 on held-out pages, **ECE** after temperature scaling (target < 3%).
- **OOD**: some classes are never trained on and must be rejected. We report the AUROC of the
  energy score (in-distribution vs held-out classes) and the share rejected at the chosen
  threshold (95th percentile of in-distribution energy on validation data).
- Ablation (planned): image only vs image plus OCR text.

## Data and licenses

| Source | Used for | License status |
|---|---|---|
| darpan-synth (chat, receipt), CORD | `chat`, `receipt` | MIT / CC-BY-4.0, `confirmed` |
| RVL-CDIP | the 16 document classes | `research-only`, `declared` only (see [data licenses](data-licenses.md)) |
| darpan-synth (web_page, mobile_app, code_ide, dashboard_chart, payment_confirmation, dialog_error, spreadsheet) | the seven other screenshot classes | MIT, `confirmed` |
| Rico, WebUI (real screenshots) | not used yet: would measure and shrink the synthetic-to-real gap | to check one by one |

**License note:** both Hub copies of RVL-CDIP list the license as `other` (IIT-CDIP / UCSF
Industry Documents terms), which is not an open license, so the registry keeps it at
`declared` and `research-only` until the terms are read and confirmed. Weights trained on it
will say so in their model card unless that check clears it. Orientation and quality models use
only open sources and are unaffected.

## Current state

The router has been retrained on Kaggle for all 25 classes (16 RVL-CDIP classes, receipt, chat
and the seven synthetic screenshot classes) at 320 px: 85.7% accuracy (target 90%), macro-F1
90.3, ECE 2.2% (target under 3%), and OOD energy AUROC 0.87 on two held-out classes (31% of
unseen-class pages rejected against 4.5% of known pages). The first run, with 18 classes at 224 px,
reached 80.6%. Synthetic-only classes are easy to separate from each other, so their share of
the macro-F1 says little until real screenshots are tested; that test set is the next step.
Details and the plan to close the gap are in [training](training.md#first-full-run-kaggle-gpu-2026-12-21).
