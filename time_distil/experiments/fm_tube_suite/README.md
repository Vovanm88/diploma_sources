# FM Tube Suite

This folder contains a runnable experiment suite for the CommonCanvas FM-distillation baseline.

Order:
1. `baseline_no_wasserstein`
2. `swd_joint`
3. `swd_displacement`
4. `swd_endpoint`
5. `sinkhorn_joint`
6. `sinkhorn_displacement`
7. `sinkhorn_endpoint`

Modes:
- `RUN_MODE=short` uses the `250-step` configs under `configs/short/`
- `RUN_MODE=long` uses the `1000-step` configs in `configs/`

That is a practical first guess from the current measurements:
- single-GPU CommonCanvas FM-tube batch-1 run was about `6.5 s/step`
- baseline noise run was about `1.4 s/step`

With batch 4 per GPU and a heavier distributed setup, `1000` steps is a multi-hour run. Use `250` for a faster pilot.

Run from repo root:

```bash
bash experiments/fm_tube_suite/run_suite.sh
```

The suite now precomputes a shared CommonCanvas cache with prompt embeddings and VAE latents before training. The
first launch is slower; subsequent runs reuse `./commoncanvas_cache/fm_tube_suite*`.

Short mode:

```bash
RUN_MODE=short bash experiments/fm_tube_suite/run_suite.sh
```

Override the accelerator config if needed:

```bash
ACCEL_CONFIG=experiments/fm_tube_suite/configs/accelerate_deepspeed_zero3_2gpu.yaml \
  bash experiments/fm_tube_suite/run_suite.sh
```
