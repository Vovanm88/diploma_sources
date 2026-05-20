#!/usr/bin/env bash
set -euo pipefail

cd /home/Ubuntu/3d_timestamp_distill

/home/Ubuntu/fmvenv/bin/accelerate launch \
  --config_file /home/Ubuntu/3d_timestamp_distill/configs/accelerate_deepspeed_zero1_2gpu.yaml \
  /home/Ubuntu/3d_timestamp_distill/train_triposg_distill.py \
  --config /home/Ubuntu/3d_timestamp_distill/configs/triposg_timestamp_progression_smoke_2gpu.yaml

