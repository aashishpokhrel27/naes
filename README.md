# Negation-Aware Evidence Scoring (NAES)

Code for *Saying No by Asking Yes: Affirmative Decomposition and Evidence
Reflection for Frozen CLIP*. NAES uses the NegSplit text decomposer to combine
affirmative matching with denied-object evidence from frozen vision-language
encoders.

## Setup

Cloning the repository alone is not sufficient: reproduction also requires
model/calibration assets, benchmark images and videos, and a GPU environment.
Complete these steps once, from the cloned repository root.

### 1. Install dependencies

Create and activate a Python environment with CUDA-compatible PyTorch and
Torchvision for your machine. Install the tested Python dependencies:

```bash
python -m pip install -r requirements-tested.txt
```

The tested package/Python inventory is recorded in
[`configs/tested_environment.json`](configs/tested_environment.json).

### 2. Obtain and extract the release assets

Obtain `release-assets.tar.gz`, `calibration-images.tar.gz`, and their adjacent
`.sha256` checksum files. Public asset download links are pending; the local
preparation workflow is described in [docs/PORTABILITY.md](docs/PORTABILITY.md).
Place the four files in a directory, verify them there, and extract:

```bash
cd /path/to/downloaded-assets
sha256sum -c release-assets.tar.gz.sha256
sha256sum -c calibration-images.tar.gz.sha256
mkdir -p extracted
tar -xzf release-assets.tar.gz -C extracted
tar -xzf calibration-images.tar.gz -C extracted
```

The extracted folders are `release-assets/` (both NegSplit checkpoints,
calibration pairs and fitted references) and `calibration-images/` (the exact
4,184 external calibration images). Setup also verifies individual asset and
calibration-image checksums.

### 3. Obtain benchmark datasets

Provide COCO val2017 images, VOC2007 images, and the MSR-VTT test videos.
The benchmark question/caption CSVs and fold definitions are included in the
repository. Use this dataset layout:

```text
/path/to/NEAT/
  raw_data/
    images/
      val2017/                 # COCO images
      VOC2007/JPEGImages/      # VOC2007 images
    videos/TestVideo/          # MSR-VTT test videos
```

`VOC_IMAGES` can point to a different VOC2007 `JPEGImages` directory.
See [dataset and asset details](docs/PORTABILITY.md) for provisioning notes.

### 4. Configure local paths

Return to the cloned repository root:

```bash
cp reproduction.env.example reproduction.env
```

Edit `reproduction.env`, setting at least:

```bash
PYTHON=/path/to/python-environment/bin/python3
RELEASE_ASSETS=/path/to/downloaded-assets/extracted/release-assets
CC3M_IMAGES=/path/to/downloaded-assets/extracted/calibration-images
NEAT_DATA_DIR=/path/to/NEAT
VOC_IMAGES=/path/to/NEAT/raw_data/images/VOC2007/JPEGImages
REPRODUCTION_OUTPUT=outputs/reproduction
```

For supporting tables, also set `TRAIN_CSV`, `DEBERTA_CHECKPOINT`, and
`VALSE_IMAGE_ROOT`, and install the `en_core_web_trf` spaCy model (tested model
version 3.8.0). These inputs are described in the example configuration and
[the supporting-table instructions](docs/SUPPORTING_REPRODUCTION.md).

### 5. Enter a GPU environment

Run the commands below on a CUDA-capable GPU machine. On a Slurm cluster,
request a GPU allocation using your site's partition/account settings, then
run inside that allocation. The reproduction wrapper does not submit a Slurm
job. It loads `reproduction.env` automatically; no manual `source` step is
required.

## Reproduce results

Run inside a GPU allocation, from the package root:

```bash
# Main tables: COCO/VOC MCQ and COCO/MSR-VTT retrieval, both primary backbones.
bash scripts/reproduce.sh main

# Supporting tables: decomposer quality, MCQ/retrieval ablations,
# VALSE/NegRefCOCOg, six transfer encoders, and latency.
bash scripts/reproduce.sh supporting
```

The wrapper verifies assets and dataset paths, installs checkpoints and
calibration inputs into a clean package when needed, builds local image
manifests, checks imports, and runs the selected evaluations with logs.
Existing installed inputs are retained. Model weights may download on first
use. Supporting stages run sequentially; latency uses the freshly generated
MCQ gate references. Latency values depend on hardware and software.

Preview either command without setup or experiments:

```bash
bash scripts/reproduce.sh main --dry-run
bash scripts/reproduce.sh supporting --dry-run
```

Results and logs are written under `outputs/reproduction/` by default;
`REPRODUCTION_OUTPUT` changes that root. MCQ reports accuracy by caption type;
retrieval reports original-caption and negated-caption recall, including R@1
and R@5. Detailed stage options are in [docs/](docs/).

Small numerical differences can occur between environments. The clean-copy
main evaluation completed successfully in the recorded environment; this does
not guarantee bit-for-bit equality with every manuscript value.

## Recorded main results

See [the measured main-table logs and CSVs](results/main/README.md) for the
clean-copy run and its [cell-by-cell manuscript comparison](results/main/comparison/comparison.md).
These retain the actual computed values. Some cells differ from the manuscript
by 0.1 percentage point at displayed precision.
