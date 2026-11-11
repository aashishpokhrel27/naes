#!/usr/bin/env bash
# Run inside a GPU allocation. PYTHON selects the installed ML environment.
set -euo pipefail
check_only=false
if [[ ${1:-} == --check-inputs ]]; then
  check_only=true
  shift
fi
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'Usage: PYTHON=python3 bash scripts/reproduce_valse_negref.sh [--check-inputs] CHECKPOINT_ROOT IMAGE_ROOT [OUTPUT_DIR]' >&2
  exit 2
fi
checkpoint_root=$(realpath "$1")
image_root=$(realpath "$2")
output_root=$(realpath -m "${3:-outputs/reproduction/valse_negref}")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/.."
python_bin=${PYTHON:-python3}
for tag in scratch berttiny; do
  "$python_bin" -u valse_negrefcocog/compute_paper_tables.py \
    --checkpoint "$checkpoint_root/negsplit-$tag" --tag "$tag" \
    --image-roots "$image_root" --out-dir "$output_root/$tag" --check-inputs
done
if $check_only; then
  exit 0
fi
mkdir -p "$output_root/logs"
for tag in scratch berttiny; do
  "$python_bin" -u valse_negrefcocog/compute_paper_tables.py \
    --checkpoint "$checkpoint_root/negsplit-$tag" --tag "$tag" \
    --image-roots "$image_root" --out-dir "$output_root/$tag" \
    2>&1 | tee "$output_root/logs/$tag.log"
done
