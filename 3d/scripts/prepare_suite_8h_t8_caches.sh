#!/usr/bin/env bash
set -euo pipefail

cd /home/Ubuntu/3d_timestamp_distill

PYTHONPATH=/home/Ubuntu/3d_timestamp_distill /home/Ubuntu/fmvenv/bin/python -m triposg_distill.cache \
  --config /home/Ubuntu/3d_timestamp_distill/configs/triposg_progression_suite_8h_t8.yaml

PYTHONPATH=/home/Ubuntu/3d_timestamp_distill /home/Ubuntu/fmvenv/bin/python -m triposg_distill.cache \
  --config /home/Ubuntu/3d_timestamp_distill/configs/triposg_sinkhorn_light_suite_8h_t8.yaml

PYTHONPATH=/home/Ubuntu/3d_timestamp_distill /home/Ubuntu/fmvenv/bin/python -m triposg_distill.cache \
  --config /home/Ubuntu/3d_timestamp_distill/configs/triposg_sinkhorn_full_suite_8h_t8.yaml

