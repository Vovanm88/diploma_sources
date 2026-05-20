# TripoSG Timestamp Distillation

LoRA-based timestamp distillation for `VAST-AI/TripoSG` with two strategies:

- `timestamp_progression`
- `timestamp_progression_sinkhorn_joint`

Training is wired for `accelerate + deepspeed` on 2 GPUs.

## Layout

- `train_triposg_distill.py`: main training entrypoint
- `benchmark_triposg_lora.py`: inference speed benchmark
- `triposg_distill/cache.py`: teacher-endpoint cache builder
- `configs/`: smoke and 4-hour configs
- `scripts/`: ready-to-run 2-GPU launch scripts
- `TripoSG/`: cloned upstream repository for API alignment

## Launch

Smoke:

```bash
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_progression_smoke_2gpu.sh
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_sinkhorn_smoke_2gpu.sh
```

4-hour runs:

```bash
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_progression_4h_2gpu.sh
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_sinkhorn_4h_2gpu.sh
```

Experiment suites:

```bash
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_suite_30m_2gpu.sh
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_suite_8h_t4_2gpu.sh
bash /home/Ubuntu/3d_timestamp_distill/scripts/run_suite_8h_t8_2gpu.sh
```

- `run_suite_30m_2gpu.sh`: 3 runs x 10 minutes each
- `run_suite_8h_t4_2gpu.sh`: 3 runs x 9600 seconds each, `teacher_steps_per_target=4`
- `run_suite_8h_t8_2gpu.sh`: 3 runs x 9600 seconds each, `teacher_steps_per_target=8`
- Suite members are `progression`, `sinkhorn_light`, and `sinkhorn_full`

Optional cache prep for 8-hour suites:

```bash
bash /home/Ubuntu/3d_timestamp_distill/scripts/prepare_suite_8h_t4_caches.sh
bash /home/Ubuntu/3d_timestamp_distill/scripts/prepare_suite_8h_t8_caches.sh
```

If caches are missing, training now falls back to live Objaverse thumbnail loading instead of failing fast.

## Logging

Each run writes:

- `logs/train_metrics.jsonl`: training metrics and throughput
- `logs/timings.jsonl`: wall-clock, step timing, checkpoint events, memory
- `logs/samples_manifest.jsonl`: preview sample records and sample completion events

Sampling is executed before intermediate checkpoints when both triggers coincide.

## Notes

- The current default anchor path is `teacher_endpoint`.
- `vae_encoded_objaverse` is intentionally not the default because upstream TripoSG VAE encoder requires extra setup noted in `TripoSG/README.md`, including `torch-cluster` and point/surface preprocessing.
- The code assumes the runtime environment is `/home/Ubuntu/fmvenv`.
