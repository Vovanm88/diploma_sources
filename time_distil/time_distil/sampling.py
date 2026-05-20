from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers import ZImagePipeline
from diffusers.utils import export_to_gif

from diffusers.utils import convert_state_dict_to_diffusers
from peft.utils import get_peft_model_state_dict


@dataclass
class SamplingPipelines:
    teacher: ZImagePipeline
    student: ZImagePipeline


def _decode_latents_frame(pipeline: ZImagePipeline, latents: torch.Tensor):
    latents = latents.to(device=pipeline.vae.device, dtype=pipeline.vae.dtype)
    latents = (latents / pipeline.vae.config.scaling_factor) + pipeline.vae.config.shift_factor
    image = pipeline.vae.decode(latents, return_dict=False)[0]
    return pipeline.image_processor.postprocess(image, output_type="pil")[0]


def _sample_student_images(
    *,
    pipeline: ZImagePipeline,
    prompt: str,
    negative_prompt: str | None,
    height: int,
    width: int,
    num_inference_steps: int,
    guidance_scale: float,
    generator: torch.Generator,
):
    frames = []
    step_metadata = []

    def _capture_step(_pipeline, _step_index, _timestep, callback_kwargs):
        frames.append(_decode_latents_frame(pipeline, callback_kwargs["latents"]))
        sigma = None
        if hasattr(_pipeline, "scheduler") and hasattr(_pipeline.scheduler, "sigmas"):
            sigma_index = min(int(_step_index), int(_pipeline.scheduler.sigmas.shape[0]) - 2)
            sigma = float(_pipeline.scheduler.sigmas[sigma_index].detach().cpu().item())
        step_metadata.append(
            {
                "frame_index": int(_step_index),
                "step_number": int(_step_index + 1),
                "timestep": float(_timestep),
                "sigma": sigma,
            }
        )
        return callback_kwargs

    result = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        callback_on_step_end=_capture_step,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    if not frames:
        frames.append(result.images[0])
    return result.images[0], frames, step_metadata


def _write_sampling_metadata(
    *,
    output_path: Path,
    train_step: int,
    prompt_index: int,
    seed: int,
    num_inference_steps: int,
    step_metadata: list[dict[str, Any]],
) -> None:
    payload = {
        "train_step": int(train_step),
        "prompt_index": int(prompt_index),
        "seed": int(seed),
        "num_inference_steps": int(num_inference_steps),
        "frame_count": int(len(step_metadata)),
        "steps": step_metadata,
    }
    metadata_path = (
        output_path / f"student_step_{train_step:06d}_t{num_inference_steps:02d}_p{prompt_index:02d}_seed{seed}_steps.json"
    )
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_lora(transformer: Any, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    state_dict = convert_state_dict_to_diffusers(get_peft_model_state_dict(transformer))
    ZImagePipeline.save_lora_weights(str(output_path), transformer_lora_layers=state_dict, safe_serialization=True)


def build_sampling_pipelines(
    *,
    model_id: str,
    teacher_transformer: Any,
    student_transformer: Any,
    dtype: torch.dtype,
    device: torch.device,
) -> SamplingPipelines:
    teacher_pipe = ZImagePipeline.from_pretrained(model_id, transformer=teacher_transformer, torch_dtype=dtype)
    teacher_pipe.to(device)
    student_pipe = ZImagePipeline(
        scheduler=copy.deepcopy(teacher_pipe.scheduler),
        vae=teacher_pipe.vae,
        text_encoder=teacher_pipe.text_encoder,
        tokenizer=teacher_pipe.tokenizer,
        transformer=student_transformer,
    )
    student_pipe.to(device)
    return SamplingPipelines(teacher=teacher_pipe, student=student_pipe)


def run_teacher_sampling(
    *,
    pipeline: ZImagePipeline,
    output_dir: str | Path,
    prompts: list[str],
    seeds: list[int],
    height: int,
    width: int,
    teacher_steps: int,
    guidance_scale: float,
    negative_prompt: str | None = None,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            image_path = output_path / f"teacher_baseline_t{teacher_steps:02d}_p{prompt_index:02d}_seed{seed}.png"
            if image_path.exists():
                continue
            generator = torch.Generator(device=pipeline.device).manual_seed(int(seed))
            result = pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=int(teacher_steps),
                guidance_scale=guidance_scale,
                generator=generator,
            )
            result.images[0].save(image_path)


def run_student_sampling(
    *,
    pipeline: ZImagePipeline,
    output_dir: str | Path,
    train_step: int,
    prompts: list[str],
    seeds: list[int],
    height: int,
    width: int,
    student_step_counts: list[int],
    guidance_scale: float,
    negative_prompt: str | None = None,
    make_gif: bool = True,
) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    step_counts = sorted({int(count) for count in student_step_counts})
    for prompt_index, prompt in enumerate(prompts):
        for seed in seeds:
            latest_frames = []
            for count in step_counts:
                generator = torch.Generator(device=pipeline.device).manual_seed(int(seed))
                image, frames, step_metadata = _sample_student_images(
                    pipeline=pipeline,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    height=height,
                    width=width,
                    num_inference_steps=count,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )
                image.save(
                    output_path / f"student_step_{train_step:06d}_t{count:02d}_p{prompt_index:02d}_seed{seed}.png"
                )
                _write_sampling_metadata(
                    output_path=output_path,
                    train_step=train_step,
                    prompt_index=prompt_index,
                    seed=seed,
                    num_inference_steps=count,
                    step_metadata=step_metadata,
                )
                latest_frames = frames
                if make_gif and frames:
                    export_to_gif(
                        frames,
                        str(
                            output_path
                            / f"student_step_{train_step:06d}_t{count:02d}_p{prompt_index:02d}_seed{seed}_steps.gif"
                        ),
                    )
            if make_gif and latest_frames:
                export_to_gif(
                    latest_frames,
                    str(output_path / f"student_step_{train_step:06d}_p{prompt_index:02d}_seed{seed}_steps.gif"),
                )
