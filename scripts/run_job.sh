#!/usr/bin/env bash
# Run from the checkout root inside the prepared environment.
set -euo pipefail
job=${1:?Usage: bash scripts/run_job.sh JOB OUTPUT.jsonl [--seed S] [--probe K]}
output=${2:?Supply a fresh JSONL path}
shift 2
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export TORCH_HOME="${TORCH_HOME:-$PWD/vendor/torch}"
python -m src.experiments run "$job" --output "$output" \
    --upstream "${JEPA_SOURCE:-vendor/jepa-wms}" \
    --checkpoint "${JEPA_WEIGHTS:-checkpoints/jepa_wm_metaworld.pth.tar}" "$@"
