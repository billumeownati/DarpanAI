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
reached 80.6%. Synthetic-only classes are easy to separate from each other, so their share of the macro-F1
says little: on real screenshots the same router reaches only 22% (see
[below](#real-screenshot-check)).
Details and the plan to close the gap are in [training](training.md#first-full-run-kaggle-gpu-2026-12-21).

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

Result for the 25-class router (320 px), raw top-1 class:

| Class | n | Recall | What the router said |
|---|---|---|---|
| chat | 3 | 0% | questionnaire 2, scientific_report 1 |
| code_ide | 11 | 55% | code_ide 6, mobile_app 1, advertisement 1, email 1 |
| dashboard_chart | 10 | 30% | scientific_report 4, dashboard_chart 3, form 1, invoice 1 |
| dialog_error | 19 | 0% | advertisement 4, email 2, chat 1, web_page 1 |
| mobile_app | 10 | 0% | receipt 3, web_page 2, scientific_report 1, resume 1 |
| spreadsheet | 4 | 0% | budget 2, email 1, scientific_report 1 |
| web_page | 25 | 36% | web_page 9, receipt 3, resume 2, chat 2 |

Overall accuracy is 22.0% (17.2% macro recall) and only
7.3% with the unknown gate, because most real screens score as out of
distribution. **The synthetic screenshot classes do not transfer to real screens.** The router
often calls a real screen a document class such as advertisement, email or scientific report,
because a real page is mostly white with text and looks more like those scans than like the
dark or colored synthetic skins. Code editors (55%) are the exception, and the dark VS Code
captures are likely why.

What the set can and cannot say:

- It is small (82 images, 3 to 25 per class) and its error bars are wide, but a gap this
  large is not noise.
- It is browser-rendered. `dialog_error` is public 404 pages only (headless Chromium does not
  render its own error pages, and native OS dialogs are missing); `mobile_app` is mobile-emulated
  web apps, not native apps; there are no real payment confirmations; `chat` has 3 images.
- Pages were reviewed by eye and login walls, bot checks and empty pages were removed.

Next: train on real screens too. That needs a separate set of real screenshots with licenses
that allow training (for example Rico or WebUI, after reading their terms), plus much more
varied synthetic skins (light themes, real fonts and spacing), keeping this set strictly for
testing.
