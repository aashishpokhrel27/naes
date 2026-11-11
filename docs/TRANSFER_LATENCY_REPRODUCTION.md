# Backbone transfer and latency

`scripts/reproduce_transfer_latency.py` orchestrates both groups sequentially.
The updated entry points have been syntax-checked, and an isolated NumPy
regression verifies transfer MCQ image indexing. No transfer experiment or
latency measurement was run during preparation. The owner executes them on
an allocated GPU; end-to-end verification remains pending.

## Transfer scope

The default variants match the six rows of `tab:backbone-transfer`:

| Variant | Frozen encoder | Pretrained tag |
|---|---|---|
| `siglip_vitb16` | ViT-B-16-SigLIP | webli |
| `siglip2_vitb32` | ViT-B-32-SigLIP2-256 | webli |
| `siglip2_vitl16` | ViT-L-16-SigLIP2-256 | webli |
| `vith14_laion2b` | ViT-H-14 | laion2b_s32b_b79k |
| `vitl14_openai` | ViT-L-14, QuickGELU | openai |
| `vitl14_laion2b` | ViT-L-14 | laion2b_s32b_b82k |

Each variant runs MCQ first: fit its own global and localized external
CC3M references and evaluate COCO-MCQ/VOC2007-MCQ. Retrieval then reads that
variant's calibration and evaluates original and negated captions on COCO
and MSR-VTT. The scratch checkpoint and fixed lambda=0.3 are shared, with no
answer-driven weight selection. MCQ averages 24 option orders; retrieval
uses two-view ordinal-rank fusion and top-50 hybrid correction.

The transfer MCQ denied-phrase indexing bug is fixed: each flat option uses
its actual image index. Four options are checked to share one image.
Transfer video galleries now average **raw** four-frame features before
normalization, matching the main retrieval protocol. MSR-VTT gate folds
also consume the same seeded RNG sequence as the main retrieval pipeline.

Inputs are the existing MCQ row/fold manifests, CC3M external pairs and raw
images, COCO/MSR-VTT paired-caption CSVs, and raw gallery images/videos.
`--external-csv` can supply a regenerated CC3M manifest. `NEAT_DATA_DIR` or
`--neat-data-dir` selects the gallery root. No cached endpoint scores are
required. Model weights may be downloaded on first use; these are large
models, so ensure adequate model-cache disk space and allocation time.

The model loader uses every GPU visible to the process for transfer; a
one-GPU Slurm step keeps it on one GPU. Default image/view/gallery batch
sizes are 8/32/16. Reduce them if memory is insufficient, using a fresh output
directory so feature provenance remains explicit.

## Latency protocol

Latency does **not** need to match the manuscript. Both absolute times and
slowdown ratios describe the measured machine, software and workload.
Default settings are OpenAI QuickGELU CLIP, 200 requests per dataset, one
discarded warm-up per request/method, and three timed repetitions.

- MCQ: decoded image and four options; native one-image CLIP versus fresh
  crop/flip encoding, NegSplit, two text views, NAES and hybrid correction.
- Retrieval: cached gallery; native original-caption encode/cosine argmax
  versus negated-query parsing, two text views, top-50 correction and
  full-gallery ordinal-rank fusion.
- Model/calibration setup, disk decoding, gallery construction and gate
  preparation are excluded. Timed regions are CUDA-synchronized; TF32 is
  disabled. Native CLIP runs before NAES within each repetition; this order
  is recorded in the protocol.
- The MCQ gate CSVs come from the completed matching component-ablation run,
  not a historical OpenAI/scratch-only helper. Their checkpoint hashes,
  backbone and global boundary are checked before timing. Gate files are
  loaded outside the timed request. Retrieval moments are prepared from
  eligible training-fold queries before measurement.
- Crop evidence uses the same local fp16 storage quantization as the main
  scorer; CLIP forward inference is float32. Flip fallback uses the actual
  mirrored view. Retrieval selects the lowest fused ordinal rank.
- NegSplit progress logging is disabled inside timed requests. The new
  optional flag affects logging only; normal evaluation retains progress.

Use the same GPU visibility for the whole run, without concurrent experiments
on that GPU if you want an interpretable speed comparison. The runner itself
starts only one evaluation process at a time.

## Commands

From the package root inside a GPU allocation:

```bash
# Input checks only (no model loading/inference/timing).
python scripts/reproduce_transfer_latency.py --stages latency \
  --checkpoint /path/to/checkpoints/negsplit-scratch \
  --neat-data-dir /path/to/NEAT --check-inputs

# Shorter hardware measurement batch first.
python scripts/reproduce_transfer_latency.py --stages latency \
  --checkpoint /path/to/checkpoints/negsplit-scratch \
  --neat-data-dir /path/to/NEAT --n 200 --repeats 3

# All six transfer encoders, MCQ then retrieval for each.
python scripts/reproduce_transfer_latency.py --stages transfer \
  --checkpoint /path/to/checkpoints/negsplit-scratch \
  --neat-data-dir /path/to/NEAT
```

The runner defaults to `outputs/reproduction/transfer_latency/`. The latency
reference-root default is `outputs/reproduction/supporting/mcq_ablation`;
pass `--mcq-reference-root` if your completed ablation files are elsewhere.
`--latency-backbones openai,laion` measures both primary encoders if desired.

Use `--variants vitl14_openai` for one transfer encoder, or a comma-separated
subset. `--dry-run` only prints commands. `--resume` reuses matching completed
transfer stages after checking checkpoint/calibration/input/batch provenance;
it never skips a selected latency measurement. Transfer retrieval calibration
is reported as a planned prerequisite during preflight and required at actual
execution, after its corresponding MCQ stage has generated it.

## Outputs and validation

Per transfer encoder, under `backbone_transfer/<variant>/`:

- `calibration.json`, `mcq_protocol.json`, `retrieval_protocol.json`.
- `mcq_accuracy.csv`: native/NAES accuracy on COCO and VOC, including types.
- `retrieval_neg_accuracy.csv`: R@1/R@5 and native/corrected R-Neg@1/@5/@10.
- Gate moments, per-question correctness and per-query retrieval ranks.
- `MCQ_COMPLETE` and `RETRIEVAL_COMPLETE` markers.

Under `latency/<backbone>/`:

- `per_request_mcq.csv`, `per_request_retrieval.csv`: timed observations and
  resulting predictions.
- `summary.csv`: median, P90 and mean per task/dataset/method.
- `slowdown_ratios.csv`: per-task/dataset median ratios.
- `PROTOCOL.json`, `COMPLETE`.

The root contains `commands.json` and separate logs under `logs/`. Completion
means execution succeeded; compare transfer scores against the manuscript
before claiming reproduction. Assess latency for valid positive timings,
expected observation counts and measurement conditions, not manuscript equality.
No automatic manuscript changes are made by either experiment.
