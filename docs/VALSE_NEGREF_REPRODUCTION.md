# VALSE-Existence and NegRefCOCOg

The manuscript evaluator is `valse_negrefcocog/compute_paper_tables.py`.
It is prepared for owner execution; no new benchmark inference was run during
preparation. Syntax and isolated reflection/anchoring formulas were checked.
The older `*_final.py` and `*_negsplit.py` entry points remain historical
references; in particular their symmetric detector scoring is not a complete
implementation of the manuscript VALSE table.

## What this evaluates

For **each of the scratch and BERT-tiny checkpoints**, VALSE reports:

- Native QuickGELU CLIP caption/foil cosine baseline.
- Independent CLIP reflection: replace only the bare-negative score by
  `2*c - evidence`.
- CLIP counterpart anchoring: negative score is the unchanged positive
  counterpart's native score plus `2*(c - evidence)`.
- OWL-ViT counterpart anchoring: the same anchored rule with detector
  confidence and its own external threshold.

Corrections require a clean bare/positive pair and a nonempty denied-object
head query. Hybrid or unresolved pairs retain both native scores and remain
in the denominator. The head query follows the source evaluator's fixed
preposition/participle stop list. CLIP evidence uses `a photo of a {query}`;
the detector uses the head phrase directly. The 505 pairs with sufficient
caption-annotation agreement are required. Ties count as errors.

NegRefCOCOg reports:

- Native CLIP region selection.
- The existing dataset-specific clause-parser contrast reference.
- NegSplit one-template raw-affirmative-minus-counterfactual contrast,
  falling back to the native phrase when no valid hybrid contrast exists.

All 440 expressions must have accessible images and distinct candidate
regions. The source NegSplit counterfactual interface is reused without
answer-dependent selection. The implementation follows the source contrast
evaluator's raw remainder and trailing-period convention, not two-view rank
fusion. Ties count as errors. Per-expression details preserve the actual text
views for auditing the rewrite.

Both benchmarks write paired 95% bootstrap intervals against the native
baseline using 10,000 source-image-cluster resamples (seed 20261006).

## Inputs and calibration

- `negsplit-scratch` and `negsplit-berttiny` checkpoint directories.
- Included `existence.json` and `NegRefCOCOg.json` annotations.
- COCO 2014 images and the VALSE Visual7W images, available by annotation
  basename. Supply an image root containing the files directly or under
  `images/`, `train2014/`, `val2014/`, or `val2017/`. The direct evaluator also
  accepts multiple directories with `--image-roots`.
- Frozen OpenAI CLIP ViT-B/32 weights used by the canonical QuickGELU loader.
- `google/owlvit-base-patch32` via Transformers, downloaded on first use if
  absent from the model cache. This may require network access on the GPU node.

The global CLIP boundary is loaded from `configs/paper_calibration.json`:
`0.21472659994783683`. The OWL-ViT boundary is `0.06`, read from
`configs/owlvit_calibration.json`. The latter preserves the discovered
historical aggregate artifact (900 scores, 30 categories); no VALSE answers
fit or select either threshold in this evaluator.

**Calibration provenance remains incomplete:** the discovered OWL-ViT
summary contains no calibration-image identifiers or per-score records.
Thus it supplies the reported parameter but does not independently establish
the manuscript's no-overlap claim or reproduce the calibration process.
Locating/reconstructing those inputs remains release work. This is separate
from running benchmark scoring with the frozen reported threshold.

## Commands

Run inside a GPU allocation using the environment that ran the other tables:

```bash
PYTHON=python3 bash scripts/reproduce_valse_negref.sh --check-inputs \
  /path/to/checkpoints /path/to/coco_images

PYTHON=python3 bash scripts/reproduce_valse_negref.sh \
  /path/to/checkpoints /path/to/coco_images \
  outputs/reproduction/valse_negref
```

The checkpoint root must contain `negsplit-scratch/` and
`negsplit-berttiny/`. Preflight checks both checkpoints and every benchmark
image before inference starts. Missing images are errors, not silent skips.

The source VALSE native/evidence computations used CPU QuickGELU CLIP;
the prepared evaluator preserves that default (`--valse-clip-device cpu`).
NegSplit and OWL-ViT use the requested GPU, and NegRefCOCOg region scoring
uses GPU CLIP. Both matrix-multiply and cuDNN TF32 are disabled. Device and
batching choices are saved rather than treated as latency measurements.

For CLIP-only VALSE diagnostics use the direct evaluator's `--skip-detector`;
this explicitly produces a partial VALSE table and is recorded in metadata.

## Outputs

Each checkpoint has its own directory with:

- `summary.csv`: benchmark, method, denominator, correct count and accuracy.
- `paired_intervals.csv`: gains over matched native CLIP and cluster CIs.
- `valse_details.csv` / `negref_details.csv`: all scored pairs/expressions.
- `valse_parses.json` / `negref_parses.json`: fresh decomposition outputs.
- `protocol.json`: checkpoint hashes, references, annotation checksums,
  routing/scoring conventions, devices and bootstrap settings.
- `COMPLETE`: written only after every selected benchmark finishes.

Separate logs are saved under `logs/`. Compare the new summaries against
`tab:valse` and intervals against `tab:valse-negref-uncertainty` before
claiming numerical reproduction. Successful execution alone does not certify
the results or resolve the external-calibration provenance gap.
