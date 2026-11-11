#!/usr/bin/env bash
# Public entry point. No scheduler submission: run inside your GPU allocation.
set -euo pipefail
usage() {
  echo 'Usage: bash scripts/reproduce.sh {main|supporting} [CONFIG_ENV] [--dry-run]' >&2
}
if [[ $# -lt 1 || $# -gt 3 ]]; then usage; exit 2; fi
mode=$1; shift
case "$mode" in main|supporting) ;; *) usage; exit 2 ;; esac
config=''; dry_run=false
for arg in "$@"; do
  if [[ "$arg" == --dry-run ]]; then dry_run=true
  elif [[ -z "$config" ]]; then config=$arg
  else usage; exit 2
  fi
done
if [[ -n "$config" ]]; then config=$(realpath "$config"); fi
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/.."
if [[ -n "$config" ]]; then
  # Config is a user-authored shell environment file.
  set -a
  source "$config"
  set +a
elif [[ -f reproduction.env ]]; then
  set -a
  source reproduction.env
  set +a
fi
python_bin=${PYTHON:-python3}
require() {
  if [[ -z "${!1:-}" ]]; then echo "Set $1 in reproduction.env (see reproduction.env.example)." >&2; exit 2; fi
}
for name in RELEASE_ASSETS CC3M_IMAGES NEAT_DATA_DIR VOC_IMAGES; do require "$name"; done
if [[ "$mode" == supporting ]]; then
  for name in TRAIN_CSV DEBERTA_CHECKPOINT VALSE_IMAGE_ROOT; do require "$name"; done
fi
export NEAT_DATA_DIR
output=${REPRODUCTION_OUTPUT:-outputs/reproduction}
run() {
  if $dry_run; then printf '%q ' "$@"; printf '\n'
  else "$@"
  fi
}
# Preflight is read-only and verifies the exact calibration image bytes.
setup=("$python_bin" scripts/setup_release.py --assets "$RELEASE_ASSETS"
       --cc3m-images "$CC3M_IMAGES" --neat-data-dir "$NEAT_DATA_DIR" --voc-images "$VOC_IMAGES")
run "${setup[@]}" --check-only
# A previous setup must be complete; never overwrite verified run inputs.
if [[ ! -f checkpoints/negsplit-scratch/negsplit.pt ]]; then
  run "${setup[@]}"
else
  for path in checkpoints/negsplit-berttiny/negsplit.pt \
    cache/outputs/cc3m_presence_calibration/external_scores.csv \
    cache/outputs/laion2b/cc3m_presence_calibration/external_scores.csv \
    cache/outputs/step2_exclusion/coco_score_inputs.pt \
    cache/outputs/step2_exclusion/voc_score_inputs.pt \
    cache/outputs/research_next/openai/grounded_reference/calibrators.json \
    cache/outputs/research_next/laion/grounded_reference/calibrators.json \
    cache/outputs/localized_reflection/openai/coco_evidence.pt \
    cache/outputs/localized_reflection/openai/voc_evidence.pt \
    cache/outputs/localized_reflection/laion/coco_evidence.pt \
    cache/outputs/localized_reflection/laion/voc_evidence.pt; do
    if [[ ! -f "$path" ]] && ! $dry_run; then
      echo "Incomplete setup: $path is missing. Run setup in a new clean copy." >&2; exit 2
    fi
  done
fi
run "$python_bin" scripts/check_release_imports.py
if [[ "$mode" == main ]]; then
  run env PYTHON="$python_bin" bash scripts/reproduce_main_tables.sh \
    checkpoints/negsplit-scratch "$output/main"
else
  core=("$python_bin" -u scripts/reproduce_supporting_tables.py
    --scratch-checkpoint checkpoints/negsplit-scratch
    --berttiny-checkpoint checkpoints/negsplit-berttiny
    --train-csv "$TRAIN_CSV" --deberta-checkpoint "$DEBERTA_CHECKPOINT"
    --neat-data-dir "$NEAT_DATA_DIR" --backbones openai,laion
    --spacy-model "${SPACY_MODEL:-en_core_web_trf}" --out-dir "$output/supporting")
  # Validate optional benchmark/baseline inputs before starting the core stages.
  run "${core[@]}" --check-inputs
  run env PYTHON="$python_bin" bash scripts/reproduce_valse_negref.sh --check-inputs \
    checkpoints "$VALSE_IMAGE_ROOT" "$output/valse_negref"
  run "${core[@]}"
  run env PYTHON="$python_bin" bash scripts/reproduce_valse_negref.sh \
    checkpoints "$VALSE_IMAGE_ROOT" "$output/valse_negref"
  # Transfer precedes latency; core MCQ gates already exist when latency checks run.
  run "$python_bin" -u scripts/reproduce_transfer_latency.py \
    --stages transfer,latency --checkpoint checkpoints/negsplit-scratch \
    --neat-data-dir "$NEAT_DATA_DIR" --mcq-reference-root "$output/supporting/mcq_ablation" \
    --out-dir "$output/transfer_latency" --resume
fi
