# Decomposer quality and core ablations

This batch prepares three evaluations supporting the manuscript. These updated
entry points have been syntax-checked and their orchestration inspected with a
dry run. They have **not been executed end to end after these changes**; the
owner will run them on an allocated GPU and compare the outputs with the paper.

| Stage | Manuscript label | What runs | Main output |
|---|---|---|---|
| `quality` | `tab:decomposer-quality` | Lexical parser, HMM, spaCy transformer wrapper, DeBERTa cascade, scratch and BERT-tiny NegSplit on supplied gold annotations | `decomposer_quality/table5_decomposer_quality.csv` |
| `crop` | `tab:crop-ablation` | A/B/C0/C/D/D2/E MCQ component ladder, both COCO and VOC | `mcq_ablation/<backbone>/<tag>/<dataset>/ladder.csv` |
| `retrieval` | `tab:retrieval-decomposition` | Full vs affirmative captions, one vs two views, fixed hybrid correction on COCO and MSR-VTT | `retrieval_ablation/<backbone>/<tag>/results.csv` |

The main ablation tables use OpenAI/scratch. `--backbones openai,laion` adds the
LAION checks. `--decomposers scratch,berttiny` adds BERT-tiny ablations; the
quality stage always evaluates both checkpoints, regardless of this option.
The gold evaluation uses the full supplied 400-row file, consistent with the
main table; it does not silently substitute an overlap-filtered appendix set.

## Inputs

- Scratch and BERT-tiny checkpoint directories, including the model, metadata,
  tokenizer and (for BERT-tiny) saved base-tokenizer directory.
- The original balanced synthetic training CSV for the HMM. It must contain
  `text,route,neg_s,neg_e,obj_s,obj_e`. It is supplied via `--train-csv`.
- The DeBERTa cascade checkpoint via `--deberta-checkpoint`, plus the installed
  spaCy `en_core_web_trf` model. The normal ML dependencies used by the main
  pipeline must be installed in the selected Python environment.
- `negsplit/annotation/annotate_me.csv`, included in this package.
- The MCQ path/row manifests, external presence pairs, localized-reference
  calibration files and raw CC3M/COCO/VOC images used by the main MCQ entry point.
- COCO/MSR-VTT paired-caption CSVs and their raw gallery images/videos. Set
  `NEAT_DATA_DIR` or pass `--neat-data-dir` to a parent containing
  `raw_data/images/val2017` and `raw_data/videos/TestVideo`.

No original-run parsed-caption JSON, gate-statistics CSV, or expected-result
array is required by these new ablation paths. Model/gallery feature caches
may still be reused. Existing local links to external files do not make the
package self-contained: anonymous download/build instructions for these inputs
remain a separate release requirement.

## Run

From the package root, inside a GPU allocation, use the Python environment
that ran the main MCQ and retrieval tables:

```bash
support_args=(
  --scratch-checkpoint /path/to/negsplit-scratch
  --berttiny-checkpoint /path/to/negsplit-berttiny
  --train-csv /path/to/balanced/train.csv
  --deberta-checkpoint /path/to/deberta-decomposer-v2
  --neat-data-dir /path/to/NEAT
  --backbones openai,laion
  --out-dir outputs/reproduction/supporting
)

# Print all commands without importing or running evaluation entry points.
python scripts/reproduce_supporting_tables.py "${support_args[@]}" --dry-run

# Check prerequisites for every selected stage; no model inference.
python scripts/reproduce_supporting_tables.py "${support_args[@]}" --check-inputs

# Run the selected stages sequentially and save a separate log for each.
python scripts/reproduce_supporting_tables.py "${support_args[@]}"
```

The runner checks all selected stages before starting inference, stops on an
error and saves partial results. Preflight checks cover required files and
basic annotation/training schemas, not successful model loading or the
accessibility of every image referenced inside a binary manifest. Those are
checked while loading the data.

Use `--stages quality`, `--stages crop`, or `--stages retrieval` to run one
group. `--skip-hmm`, `--skip-spacy`, and `--skip-deberta` are explicit optional
baseline exclusions; using them produces a partial quality table and is
recorded in the protocol. They are not needed for the full run.

## Protocol and output checks

- MCQ reflection and hybrid correction share the corrected main-table
  implementation: original-image denied-phrase evidence, frozen global
  references, current-backbone/checkpoint training-fold gate moments and
  fixed lambda=0.3. Row A retains the historical original-plus-flip global
  representation; it is a two-template control, not the single-template
  native CLIP baseline. D/E should be compared with the same checkpoint's
  independent/conditioned main MCQ rows.
- Retrieval infers NegSplit parses fresh and calls the corrected main
  retrieval implementation for its final row. It no longer asserts against
  historical fixed-weight outputs. Its affirmative two-view ranks are checked
  against the same-run main scorer as an internal consistency check.
- MCQ averages all 24 option permutations. Both ablations use 10,000 paired
  source-image/video-cluster bootstrap resamples by default. The seed, number
  of draws, boundaries and checkpoint hashes are recorded. `adjacent_deltas.csv`
  contains the confidence intervals; retrieval also includes final-minus-first.
- Quality writes per-system predictions and per-example metric details, and
  saves the aggregate table after each system. DeBERTa denied-object metrics
  are intentionally unavailable, matching the manuscript's dash.
- Every stage writes `COMPLETE` only after it finishes. The runner's top-level
  `COMPLETE` means all selected stages finished, not that numerical agreement
  with the manuscript has been established.

Expected small differences in the main-table runs have not been hidden. The
manuscript's ablation table also includes historical values that may differ
from the newly aligned main scorer. Compare the newly produced tables and
protocols before making a reproduction claim; do not replace computed scores
with historical expected scores.

## Remaining release coverage

This batch does not certify VALSE/NegRefCOCOg, backbone-transfer, latency,
training-data generation/training, or the other appendix analyses. In
particular, the existing VALSE detector-only entry point is not a complete
implementation of the manuscript's CLIP reflection and counterpart-anchoring
rows, and the separate OWL-ViT calibration provenance remains unresolved.
Those require their own preparation and verification before the release can
claim to reproduce the entire manuscript.
