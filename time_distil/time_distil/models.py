from __future__ import annotations

from typing import Any

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline, ZImageTransformer2DModel
from peft import LoraConfig


def load_transformer(model_id: str, transformer_id: str | None, dtype: torch.dtype) -> ZImageTransformer2DModel:
    source = transformer_id or model_id
    return ZImageTransformer2DModel.from_pretrained(source, subfolder="transformer", torch_dtype=dtype)


def add_lora(transformer: ZImageTransformer2DModel, lora_cfg: Any) -> None:
    rank = int(lora_cfg.rank)
    transformer.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=int(lora_cfg.get("alpha", rank)),
            init_lora_weights="gaussian",
            target_modules=list(lora_cfg.target_modules),
        )
    )
    for name, param in transformer.named_parameters():
        param.requires_grad = "lora" in name


def maybe_quantize_and_freeze(model: Any, quantize_mode: str | None) -> None:
    if quantize_mode is None:
        return
    from optimum.quanto import freeze, qfloat8, qint8, quantize

    weights = {"qfloat8": qfloat8, "qint8": qint8}[quantize_mode]
    quantize(model, weights=weights)
    freeze(model)


def trainable_lora_parameters(transformer: ZImageTransformer2DModel):
    return [p for p in transformer.parameters() if p.requires_grad]


def load_scheduler(model_id: str) -> FlowMatchEulerDiscreteScheduler:
    return FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")


def load_text_encoding_pipeline(model_id: str, dtype: torch.dtype) -> ZImagePipeline:
    return ZImagePipeline.from_pretrained(model_id, transformer=None, vae=None, torch_dtype=dtype)


def load_vae(model_id: str, dtype: torch.dtype) -> AutoencoderKL:
    return AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
