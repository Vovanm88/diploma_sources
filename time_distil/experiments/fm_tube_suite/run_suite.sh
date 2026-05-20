#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_DIR="$ROOT_DIR/experiments/fm_tube_suite/configs"
RUN_MODE="${RUN_MODE:-long}"

case "$RUN_MODE" in
  short|long) ;;
  *)
    echo "RUN_MODE must be 'short' or 'long', got: $RUN_MODE" >&2
    exit 1
    ;;
esac

if [[ "$RUN_MODE" == "short" ]]; then
  CONFIG_DIR="$CONFIG_DIR/short"
else
  :
fi

DEFAULT_ACCEL_CONFIG="$ROOT_DIR/experiments/fm_tube_suite/configs/accelerate_deepspeed_zero3_2gpu.yaml"

ACCEL_CONFIG="${ACCEL_CONFIG:-$DEFAULT_ACCEL_CONFIG}"

cd "$ROOT_DIR"

if [[ -f "$ACCEL_CONFIG" ]]; then
  LAUNCH=(accelerate launch --config_file "$ACCEL_CONFIG")
else
  LAUNCH=(python)
fi

EXPERIMENTS=(
  baseline_no_wasserstein
  swd_joint
  swd_displacement
  swd_endpoint
  sinkhorn_joint
  sinkhorn_displacement
  sinkhorn_endpoint
)

export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PREP_CONFIG="$CONFIG_DIR/baseline_no_wasserstein.yaml"
if [[ -f "$PREP_CONFIG" ]]; then
  echo
  echo "=== Preparing CommonCanvas cache ==="
  echo "Config: $PREP_CONFIG"
  echo
  python prepare_zimage_commoncanvas_cache.py --config "$PREP_CONFIG" 2>&1
fi

for name in "${EXPERIMENTS[@]}"; do
  cfg="$CONFIG_DIR/${name}.yaml"

  if [[ ! -f "$cfg" ]]; then
    echo "Config not found: $cfg" >&2
    exit 1
  fi

  echo
  echo "=== Running ${name} ==="
  echo "Config: $cfg"
  echo

  "${LAUNCH[@]}" train_zimage_time_distil.py --config "$cfg" 2>&1
done
