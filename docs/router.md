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

The latest router (Kaggle kernel version 4) is trained on all 25 classes at 320 px, with real
screenshot samples added for `web_page`, `mobile_app`, `code_ide` and `spreadsheet`: 86.2%
accuracy (target 90%), macro-F1 89.9, ECE 2.3% (target under 3%), OOD energy AUROC 0.89. Its test
pages differ from the previous run's, so these are not directly comparable with that run's 85.7%.
On the real-screenshot test set it reaches only 24% (see [below](#real-screenshot-check)).
Details are in [training](training.md#router-retrain-with-real-screen-samples-kaggle-kernel-version-4).

## Real-screenshot check

The screenshot classes are trained on synthetic pages only, so synthetic accuracy cannot show
how the router does on real screens. A small test set of 82 real screenshots (public pages
and open-source web apps, rendered with headless Chromium) measures it. The sources and a
license note for each are in `benchmarks/screens_sources.yaml`; the images stay local
(`data/real-screens`, git-ignored) and are never used for training.

```bash
uv run darpan-bench screens capture     # render the listed pages
uv run darpan-bench screens eval        # router accuracy on them
```

Results for the 25-class router (320 px), raw top-1 class, before and after adding the real
training samples:

| Class | n | Recall, synthetic only | Recall, with real samples |
|---|---|---|---|
| chat | 3 | 0% | 0% |
| code_ide | 11 | 55% | 55% |
| dashboard_chart | 10 | 30% | 10% |
| dialog_error | 19 | 0% | 5% |
| mobile_app | 10 | 0% | 100% |
| spreadsheet | 4 | 0% | 50% |
| web_page | 25 | 36% | 0% |
| **All** | 82 | **22.0%** | **24.4%** |

Macro recall rose from 17.2% to 31.4% and accuracy with the unknown gate from 7.3% to 15.9%, but
**the router still does not work on real screens**. It now answers `mobile_app` for 64 of the 82
images, so the 100% recall on that class says little.

The same model gets 164 of the 167 held-out `ext-screens` frames right (about 98%). It has learned
the two training sources, not the classes: every real `web_page`, `code_ide` and `spreadsheet`
sample is an OSWorld desktop frame, and the phone screenshots are the most varied class, which
plausibly makes `mobile_app` the fallback for unfamiliar screens (not tested).

What the set can and cannot say:

- It is small (82 images, 3 to 25 per class) and its error bars are wide, but a gap this
  large is not noise.
- It is browser-rendered. `dialog_error` is public 404 pages only (headless Chromium does not
  render its own error pages, and native OS dialogs are missing); `mobile_app` is mobile-emulated
  web apps, not native apps; there are no real payment confirmations; `chat` has 3 images.
- Pages were reviewed by eye and login walls, bot checks and empty pages were removed.

Next: each screenshot class needs real samples from more than one source (different operating
systems, browsers, themes and viewport shapes), and `chat`, `dashboard_chart` and `dialog_error`
have none yet. This set stays strictly for testing.
