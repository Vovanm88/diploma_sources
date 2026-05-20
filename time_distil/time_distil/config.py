from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from omegaconf import OmegaConf


DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "pretrained_model_name_or_path": "Tongyi-MAI/Z-Image",
        "pretrained_transformer": None,
        "dtype": "bf16",
        "quantize": None,
        "gradient_checkpointing": True,
        "compile": {
            "enabled": False,
            "teacher": True,
            "student": False,
            "backend": "inductor",
            "mode": "reduce-overhead",
            "dynamic": True,
            "fullgraph": False,
        },
        "lora": {
            "rank": 16,
            "alpha": 16,
            "target_modules": ["to_k", "to_q", "to_v", "to_out.0"],
        },
        "latent_channels": 16,
        "vae_scale_factor": 8,
    },
    "data": {
        "source": "text_cache",
        "metadata_path": "/home/Ubuntu/imagenet/metadata.jsonl",
        "commoncanvas_dataset": "common-canvas/commoncatalog-cc-by",
        "commoncanvas_subdir": "0/least_dim_range=1024-2048/aspect_ratio_bucket=1-1",
        "max_shards": 2,
        "caption_field": "caption",
        "id_field": None,
        "max_captions": None,
        "image_size": 1024,
        "seed": 0,
    },
    "text_cache": {
        "cache_dir": "./zimage_text_cache",
        "shard_size": 1024,
        "max_sequence_length": 512,
        "include_negative": False,
        "negative_prompt": "",
        "encode_batch_size": 8,
    },
    "commoncanvas_cache": {
        "cache_dir": "./commoncanvas_cache",
        "shard_size": 256,
        "encode_batch_size": 4,
    },
    "distillation": {
        "input_source": "noise",
        "strategy": "skip_step_teacher",
        "teacher_steps_per_target": 4,
        "student_substeps": 1,
        "loss": "mse",
        "timestep_sampling": "uniform",
        "tube_rho": 0.0,
        "tube_mode": "none",
        "lambda_pair": 1.0,
        "lambda_swd": 0.0,
        "swd_projections": 8,
        "joint_gamma": 1.0,
        "distribution_loss": "none",
        "wasserstein_space": "joint",
        "sinkhorn_epsilon": 0.1,
        "sinkhorn_iters": 20,
        "offload_aux_models": False,
    },
    "train": {
        "output_dir": "./zimage_time_distil_runs/base_lora",
        "train_batch_size": 1,
        "num_workers": 0,
        "max_train_steps": 1000,
        "gradient_accumulation_steps": 1,
        "learning_rate": 5e-5,
        "lr_scheduler": "constant",
        "lr_warmup_steps": 0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_weight_decay": 0.01,
        "adam_epsilon": 1e-8,
        "max_grad_norm": 1.0,
        "mixed_precision": "bf16",
        "report_to": None,
        "tracker_project_name": "zimage_time_distil",
        "resolution": 1024,
        "seed": 0,
        "device_specific_seed": False,
    },
    "sample": {
        "enabled": True,
        "every_steps": 250,
        "prompts": ["a photo of a golden retriever in a field"],
        "negative_prompt": "",
        "height": 1024,
        "width": 1024,
        "teacher_steps": 24,
        "guidance_scale": 5.0,
        "seeds": [0],
        "student_step_counts": [24, 16, 12, 8, 4, 2],
        "gif": True,
    },
    "checkpoint": {
        "every_steps": 200,
        "total_limit": 5,
    },
    "logging": {
        "logging_dir": "logs",
        "metrics_file": "train_metrics.jsonl",
    },
}


def _deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str) -> Any:
    user = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    merged = _deep_update(deepcopy(DEFAULT_CONFIG), user or {})
    return OmegaConf.create(merged)


def torch_dtype(name: str):
    import torch

    aliases = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if name not in aliases:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {sorted(aliases)}")
    return aliases[name]
