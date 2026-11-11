#!/usr/bin/env bash
# Run inside a GPU allocation. PYTHON may select an installed environment.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: PYTHON=python3 bash scripts/reproduce_main_tables.sh CHECKPOINT [OUTPUT_DIR]" >&2
  exit 2
fi
checkpoint=$(realpath "$1")
output=$(realpath -m "${2:-outputs/reproduction/manuscript_aligned}")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/.."
python_bin=${PYTHON:-python3}
mkdir -p "$output/mcq" "$output/retrieval"
"$python_bin" -u pipeline/core/scripts/compute_fresh_tables.py \
  --checkpoint "$checkpoint" --backbone openai,laion --datasets coco,voc \
  --device cuda --workers 4 --out-dir "$output/mcq" \
  2>&1 | tee "$output/mcq/run.log"
for backbone in openai laion; do
  "$python_bin" -u pipeline/core/scripts/retrieval_r5_and_rneg5.py \
    --checkpoint "$checkpoint" --tag manuscript_aligned --backbone "$backbone" \
    --datasets coco,msrvtt --device cuda --out-dir "$output/retrieval/$backbone" \
    2>&1 | tee "$output/retrieval/${backbone}.log"
done
