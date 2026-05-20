from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from triposg_distill.config import load_config, torch_dtype
from triposg_distill.models import add_lora, load_pipeline, load_transformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark TripoSG LoRA inference speed.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--lora-path", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dtype = torch_dtype(cfg.model.dtype)
    pipe = load_pipeline(cfg.model.pretrained_model_name_or_path, dtype)
    if args.lora_path:
        student = load_transformer(cfg.model.pretrained_model_name_or_path, cfg.model.transformer_subfolder, dtype)
        student = add_lora(student, cfg.model.lora)
        state = torch.load(Path(args.lora_path) / "adapter_model.bin", map_location="cpu")
        student.load_state_dict(state, strict=False)
        pipe.transformer = student
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe.to(device)
    size = int(cfg.data.image_size)
    images = [Image.new("RGB", (size, size), color=(255, 255, 255)) for _ in range(int(cfg.sample.num_preview_samples))]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    _ = pipe(
        image=images,
        num_inference_steps=int(cfg.distillation.student_substeps),
        guidance_scale=float(cfg.sample.guidance_scale),
        num_shapes_per_prompt=1,
        num_tokens=2048,
        use_flash_decoder=False,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = {
        "device": device,
        "elapsed_seconds": elapsed,
        "cuda_max_memory_allocated": float(torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0.0),
        "batch_size": int(cfg.sample.num_preview_samples),
    }
    output = Path(cfg.train.output_dir) / "benchmark_metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
