# Portable setup

Run commands from the release root. Experiments remain owner-executed.
The local GPU runs succeeded, but this is not yet a verified clean-download
release. Transfer numerical reconciliation is deferred.

## Environment and assets

Create a Python environment and install `requirements.txt`. CUDA-compatible
PyTorch must be installed for your machine. Direct dependency versions are recorded in `requirements-tested.txt`; the full
installed inventory is in `configs/tested_environment.json`. A fresh-environment
installation remains to be tested.

Supply the two NegSplit checkpoint directories outside the source tree or
under `checkpoints/negsplit-scratch` and `checkpoints/negsplit-berttiny`.
Each requires `negsplit.pt`, `negsplit_meta.json`, and `tokenizer.json`;
the BERT-tiny checkpoint also requires its `base_tokenizer` directory.
A local checksummed checkpoint bundle is now prepared; anonymous hosting remains pending.

Point `NEAT_DATA_DIR` at the root containing
`raw_data/images/val2017`, VOC2007 images, and
`raw_data/videos/TestVideo`. Supporting runners accept `--neat-data-dir`.
VALSE/NegRefCOCOg separately accept their COCO/Visual7W image root.
Do not reuse another machine's serialized image-path manifests.

## Build local MCQ manifests

This step reads CSVs and images; it does not run model inference:

```bash
python pipeline/core/scripts/build_mcq_cache_manifests.py \
  --coco-images /path/to/val2017 \
  --voc-images /path/to/VOC2007/JPEGImages \
  --backbones openai,laion
```

It writes the current `cache/outputs/localized_reflection/<backbone>/`
and `cache/outputs/step2_exclusion/` locations. Rows and image manifests
contain paths resolved against the supplied directories. Rebuild them after
moving datasets. Back up existing manifests before rebuilding a verified run.

## External calibration

Both encoders require their CC3M `external_scores.csv` files and the images
referenced by `image_path`. These are not supplied by benchmark downloads.
Portable exact pair manifests and image hashes are now bundled. A separate
local archive contains the exact calibration images; public distribution and
complete calibration provenance remain pending. Relocating those
images requires updating their manifest paths while preserving pair labels,
splits, and ordering. Do not substitute benchmark images for calibration.

Once those inputs are provisioned, the builder commands are:

```bash
for backbone in openai laion; do
  python pipeline/core/scripts/build_external_calibration.py --backbone "$backbone"
  python pipeline/core/scripts/build_grounded_reference.py --backbone "$backbone"
done
```

These commands load models and perform feature extraction: run them yourself
in a GPU allocation. They now default to `cache/outputs/research_next`, matching
the evaluators. Frozen global references remain in
`configs/paper_calibration.json`; these builders produce local references.
Rebuilt references can differ from historical artifacts and need validation.

## Audit and remaining release gates

```bash
python scripts/audit_portability.py --out outputs/portability/audit.json
```

This read-only audit lists external/broken symlinks and inventories calibration
image accessibility. A passing inventory on the author's machine alone does
not establish portability. External links must be replaced by documented
provisioning or self-contained assets, not copied blindly into a public release.

Still pending: anonymous asset distribution; OWL-ViT calibration source IDs and
regeneration records; optional training-source provisioning; a clean environment
installation test; and the separately scheduled anonymity/content audit.
Generated outputs, caches, private environment files, and local checkpoints
are excluded by `.gitignore`; ignore rules do not remove already tracked files
or sanitize history. No publishing or Git mutation is performed by this setup.

## Prepared asset bundle and clean-folder test

The local candidate bundle is `outputs/portability/release-assets.tar.gz`,
with its archive checksum in the adjacent `.sha256` file. It includes the
minimal inference files for both checkpoints, encoder-specific calibration
pair CSVs and localized references, frozen reference configs, and a per-file
SHA-256 manifest. `calibration_images.json` lists the 4,184 required image
keys and hashes; no third-party images are included. Pair ordering, labels,
and splits are preserved. Image keys are relative shard/filename paths;
setup verifies their exact bytes before rebinding paths to the new machine.
Training logs and tokenizer build working directories are omitted.

To rebuild a bundle after an intentional asset change, use a new destination:

```bash
python scripts/prepare_release_assets.py \
  --checkpoint-root /path/to/checkpoints \
  --out-dir /path/to/new-release-assets --archive
```

`requirements-tested.txt` pins the direct dependencies installed during the
local reproductions; `configs/tested_environment.json` inventories all installed
package versions and Python. This is an environment snapshot, not a verified
cross-platform resolver lock. Install PyTorch/torchvision for the target CUDA
platform, then install the pinned dependencies in a fresh environment:

```bash
python -m pip install -r requirements-tested.txt
```

The optional spaCy baseline additionally requires `en_core_web_trf` (tested
model version 3.8.0). Its model download and optional DeBERTa baseline weights
remain separate from the minimal inference bundle.

Export a source-only test copy without using Git:

```bash
python scripts/export_clean_package.py --dest /path/to/clean-release-test
```

The exporter excludes generated caches/results, weights, Git history and machine
configuration. It preserves benchmark CSVs, annotations and fold descriptions.
The export is not an anonymity approval; content review remains pending.

From that clean copy, point to the extracted asset bundle and your datasets:

```bash
python scripts/setup_release.py \
  --assets /path/to/release-assets \
  --cc3m-images /path/to/cc3m/images \
  --neat-data-dir /path/to/NEAT \
  --voc-images /path/to/NEAT/raw_data/images/VOC2007/JPEGImages \
  --check-only
```

Remove `--check-only` to install into the clean copy. Setup refuses to overwrite
checkpoint or calibration files. It copies assets as regular files, rewrites
only calibration image paths, builds local MCQ manifests, and writes
`local_paths.env`. No scoring or model inference runs. A failed setup can leave
partial outputs; use a new clean copy rather than overwriting them.

Then run the main evaluation yourself in a GPU allocation:

```bash
source local_paths.env
PYTHON=python3 bash scripts/reproduce_main_tables.sh \
  checkpoints/negsplit-scratch outputs/reproduction/clean_install
```

Use the existing stage-specific documentation for supporting, transfer, latency,
and VALSE tests. A main-table test alone does not verify every optional stage.
Anonymous asset hosting and acquisition of the exact calibration image bytes
are still required for an independent downloader. A different CC3M mirror or
resizing pipeline is not guaranteed to reproduce those bytes. The archive is
prepared locally and has not been uploaded or published.

A second local candidate archive, `outputs/portability/calibration-images.tar.gz`,
contains the exact required calibration images under `calibration-images/` and
an allowlisted `sources.json` with original URLs and image dimensions where
available. It has its own adjacent archive SHA-256 file. This removes reliance
on the author's source directories for a local clean-copy test. Neither asset
archive is published or approved for anonymous public distribution yet.

To prepare that image archive again:

```bash
python scripts/package_calibration_images.py \
  --assets /path/to/release-assets \
  --cc3m-images /path/to/original/cc3m/images \
  --out /path/to/calibration-images.tar.gz
```

Extract the supplied archives into an asset directory and pass the extracted
`calibration-images/` folder to `--cc3m-images`. The source URLs are provenance;
re-downloading/resizing them is not guaranteed to produce identical image bytes.

Local verification completed: a source-only export into `/tmp` passed full
asset installation and MCQ manifest rebuilding using the existing Python
reproduction environment. It verified all calibration image hashes and every
referenced MCQ/retrieval gallery file. No model inference ran. Installation in
a newly created Python environment and evaluation from extracted image assets
remain owner-executed checks.

Before starting experiments in a new export, check all evaluation entry-point
imports with the selected environment (no models are loaded):

```bash
python scripts/check_release_imports.py
```

The source exporter includes `final_results/`: its parser adapter is a
transitive import dependency of the main MCQ scorer. An earlier export omitted
this directory. Existing test copies can be repaired by copying the two Python
files from the source package's `final_results/` into their own `final_results/`
directory; no asset setup or checksum changes are needed.
