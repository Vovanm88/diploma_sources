from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import shutil
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from diffusers.utils.torch_utils import is_compiled_module
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from time_distil.commoncanvas_cache import (
    CommonCanvasCacheDataset,
    collate_commoncanvas_cache,
    load_manifest as load_commoncanvas_cache_manifest,
    validate_manifest as validate_commoncanvas_cache_manifest,
)
from time_distil.commoncanvas import CommonCanvasDataset, collate_commoncanvas
from time_distil.config import load_config, torch_dtype
from time_distil.models import (
    add_lora,
    load_scheduler,
    load_text_encoding_pipeline,
    load_transformer,
    load_vae,
    maybe_quantize_and_freeze,
    trainable_lora_parameters,
)
from time_distil.sampling import build_sampling_pipelines, run_student_sampling, run_teacher_sampling, save_lora
from time_distil.strategies import build_strategy, prompt_embeds_to_model_input
from time_distil.text_cache import TextCacheDataset, collate_text_cache, load_manifest, validate_manifest

logger = get_logger(__name__, log_level="INFO")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a time-distilled Z-Image Base LoRA from cached text shards.")
    parser.add_argument("--config", required=True, help="Path to time-distil YAML config.")
    return parser.parse_args()


def unwrap_model(accelerator: Accelerator, model):
    model = accelerator.unwrap_model(model)
    return model._orig_mod if is_compiled_module(model) else model


def maybe_compile_model(model, compile_cfg):
    if not bool(compile_cfg.get("enabled", False)):
        return model
    return torch.compile(
        model,
        backend=compile_cfg.get("backend", "inductor"),
        mode=compile_cfg.get("mode", "reduce-overhead"),
        dynamic=bool(compile_cfg.get("dynamic", True)),
        fullgraph=bool(compile_cfg.get("fullgraph", False)),
    )


def enable_stable_gradient_checkpointing(model) -> None:
    def _gradient_checkpointing_func(module, *args):
        return torch.utils.checkpoint.checkpoint(
            module.__call__,
            *args,
            use_reentrant=False,
            determinism_check="none",
        )

    model.enable_gradient_checkpointing(gradient_checkpointing_func=_gradient_checkpointing_func)


def _cleanup_checkpoints(output_dir: Path, total_limit: int | None) -> None:
    if total_limit is None:
        return
    checkpoints = [p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")]
    checkpoints.sort(key=lambda p: int(p.name.split("-")[-1]))
    excess = len(checkpoints) - int(total_limit) + 1
    for path in checkpoints[: max(0, excess)]:
        shutil.rmtree(path)


def _append_metrics(metrics_path: Path, payload: dict) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True) + "\n")


def _copy_teacher_baselines(baseline_dir: Path, series_dir: Path) -> None:
    series_dir.mkdir(parents=True, exist_ok=True)
    for path in baseline_dir.glob("teacher_baseline_*.png"):
        target = series_dir / path.name
        if not target.exists():
            shutil.copy2(path, target)


def _encode_prompt_batch(tokenizer, text_encoder, captions: list[str], *, max_sequence_length: int, device, dtype):
    inputs = tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device) if "attention_mask" in inputs else None
    with torch.no_grad():
        outputs = text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
    prompt_embeds = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
    return prompt_embeds.to(dtype=dtype)


def _encode_image_latents(vae, pixel_values: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    with torch.no_grad():
        encoded = vae.encode(pixel_values.to(device=vae.device, dtype=dtype)).latent_dist.sample()
    shift = float(getattr(vae.config, "shift_factor", 0.0))
    scale = float(getattr(vae.config, "scaling_factor", 1.0))
    return (encoded - shift) * scale


def _maybe_move_module(module, device: torch.device | str, *, dtype: torch.dtype | None = None) -> None:
    if module is None:
        return
    if dtype is None:
        module.to(device)
    else:
        module.to(device, dtype=dtype)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    output_dir = Path(cfg.train.output_dir)
    logging_dir = output_dir / cfg.logging.logging_dir
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        mixed_precision=cfg.train.mixed_precision,
        log_with=cfg.train.report_to,
        project_config=ProjectConfiguration(project_dir=str(output_dir), logging_dir=str(logging_dir)),
    )

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        logging_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(cfg.train.seed), device_specific=bool(cfg.train.get("device_specific_seed", False)))

    dtype = torch_dtype(cfg.model.dtype)
    model_id = cfg.model.pretrained_model_name_or_path
    data_source = str(cfg.data.source)
    input_source = str(cfg.distillation.input_source)
    if data_source == "text_cache":
        manifest = load_manifest(cfg.text_cache.cache_dir)
        validate_manifest(manifest, model_id=model_id, max_sequence_length=cfg.text_cache.max_sequence_length)
        dataset = TextCacheDataset(cfg.text_cache.cache_dir, dtype=dtype)
        collate_fn = collate_text_cache
    elif data_source == "commoncanvas_cache":
        manifest = load_commoncanvas_cache_manifest(cfg.commoncanvas_cache.cache_dir)
        validate_commoncanvas_cache_manifest(
            manifest,
            model_id=model_id,
            max_sequence_length=cfg.text_cache.max_sequence_length,
            image_size=cfg.data.image_size,
            dataset_id=cfg.data.commoncanvas_dataset,
            subdir=cfg.data.commoncanvas_subdir,
        )
        dataset = CommonCanvasCacheDataset(cfg.commoncanvas_cache.cache_dir, dtype=dtype)
        collate_fn = collate_commoncanvas_cache
    elif data_source == "commoncanvas":
        dataset = CommonCanvasDataset(
            dataset_id=cfg.data.commoncanvas_dataset,
            subdir=cfg.data.commoncanvas_subdir,
            max_shards=cfg.data.max_shards,
            caption_field=cfg.data.caption_field,
            image_size=cfg.data.image_size,
        )
        collate_fn = collate_commoncanvas
    else:
        raise ValueError(f"Unknown data.source {data_source!r}")
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.train.train_batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
    )
    if data_source == "text_cache" and input_source == "image":
        raise ValueError("distillation.input_source=image requires data.source=commoncanvas")

    teacher = load_transformer(model_id, cfg.model.pretrained_transformer, dtype=dtype)
    student = load_transformer(model_id, cfg.model.pretrained_transformer, dtype=dtype)
    maybe_quantize_and_freeze(teacher, cfg.model.quantize)
    teacher.requires_grad_(False)
    teacher.eval()
    if bool(cfg.model.compile.get("enabled", False)) and bool(cfg.model.compile.get("teacher", True)):
        teacher = maybe_compile_model(teacher, cfg.model.compile)
    add_lora(student, cfg.model.lora)
    if cfg.model.gradient_checkpointing:
        enable_stable_gradient_checkpointing(student)
    student.train()

    scheduler = load_scheduler(model_id)
    sampling_step_counts = [int(cfg.sample.teacher_steps), *[int(count) for count in cfg.sample.student_step_counts]]
    scheduler.set_timesteps(max(sampling_step_counts), device=accelerator.device)
    strategy = build_strategy(cfg.distillation)

    optimizer = torch.optim.AdamW(
        trainable_lora_parameters(student),
        lr=cfg.train.learning_rate,
        betas=(cfg.train.adam_beta1, cfg.train.adam_beta2),
        weight_decay=cfg.train.adam_weight_decay,
        eps=cfg.train.adam_epsilon,
    )
    lr_scheduler = get_scheduler(
        cfg.train.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=int(cfg.train.lr_warmup_steps) * accelerator.num_processes,
        num_training_steps=int(cfg.train.max_train_steps) * accelerator.num_processes,
    )

    student, optimizer, dataloader, lr_scheduler = accelerator.prepare(student, optimizer, dataloader, lr_scheduler)
    if bool(cfg.model.compile.get("enabled", False)) and bool(cfg.model.compile.get("student", False)):
        student = maybe_compile_model(student, cfg.model.compile)
    teacher.to(accelerator.device, dtype=dtype)
    tokenizer = None
    text_encoder = None
    vae = None
    offload_aux_models = bool(cfg.distillation.get("offload_aux_models", False))
    if data_source == "commoncanvas":
        text_pipe = load_text_encoding_pipeline(model_id, dtype=dtype)
        tokenizer = text_pipe.tokenizer
        text_encoder = text_pipe.text_encoder
        text_encoder.requires_grad_(False)
        text_encoder.eval()
        _maybe_move_module(text_encoder, "cpu" if offload_aux_models else accelerator.device, dtype=dtype)
        del text_pipe
    if input_source == "image":
        vae = load_vae(model_id, dtype=dtype)
        vae.requires_grad_(False)
        vae.eval()
        _maybe_move_module(vae, "cpu" if offload_aux_models else accelerator.device, dtype=dtype)

    if accelerator.is_main_process:
        accelerator.init_trackers(cfg.train.tracker_project_name, {"model_id": model_id})

    latent_size = int(cfg.train.resolution) // int(cfg.model.vae_scale_factor)
    metrics_path = logging_dir / cfg.logging.metrics_file
    progress_bar = tqdm(range(int(cfg.train.max_train_steps)), disable=not accelerator.is_local_main_process, desc="Steps")
    global_step = 0
    train_loss = 0.0
    data_iter = iter(dataloader)
    sampling_pipelines = None
    teacher_baseline_done = False

    while global_step < int(cfg.train.max_train_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        with accelerator.accumulate(student):
            batch_size = len(batch["sample_id"])
            if data_source in {"text_cache", "commoncanvas_cache"}:
                prompt_source = batch["prompt_embeds"]
            else:
                if offload_aux_models:
                    _maybe_move_module(text_encoder, accelerator.device, dtype=dtype)
                prompt_source = _encode_prompt_batch(
                    tokenizer,
                    text_encoder,
                    list(batch["caption"]),
                    max_sequence_length=int(cfg.text_cache.max_sequence_length),
                    device=accelerator.device,
                    dtype=dtype,
                )
                if offload_aux_models:
                    _maybe_move_module(text_encoder, "cpu", dtype=dtype)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            prompt_embeds = prompt_embeds_to_model_input(prompt_source, accelerator.device, dtype)
            if input_source == "noise":
                latents = torch.randn(
                    (batch_size, int(cfg.model.latent_channels), latent_size, latent_size),
                    device=accelerator.device,
                    dtype=dtype,
                )
                result = strategy.compute_loss(
                    student=student,
                    teacher=teacher,
                    scheduler=copy.deepcopy(scheduler),
                    latents=latents,
                    prompt_embeds=prompt_embeds,
                )
            elif input_source == "image":
                if data_source == "commoncanvas_cache":
                    x0 = batch["latents"].to(accelerator.device, dtype=dtype)
                else:
                    if offload_aux_models:
                        _maybe_move_module(vae, accelerator.device, dtype=dtype)
                    x0 = _encode_image_latents(vae, batch["pixel_values"], dtype=dtype).to(
                        accelerator.device,
                        dtype=dtype,
                    )
                    if offload_aux_models:
                        _maybe_move_module(vae, "cpu", dtype=dtype)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                x1 = torch.randn_like(x0)
                result = strategy.compute_loss(
                    student=student,
                    teacher=teacher,
                    scheduler=copy.deepcopy(scheduler),
                    x0=x0,
                    x1=x1,
                    prompt_embeds=prompt_embeds,
                )
            else:
                raise ValueError(f"Unknown distillation.input_source {input_source!r}")
            loss = result.loss
            avg_loss = accelerator.gather(loss.detach().repeat(batch_size)).mean()
            train_loss += avg_loss.item() / int(cfg.train.gradient_accumulation_steps)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(student.parameters(), cfg.train.max_grad_norm)
            optimizer.step()
            if accelerator.sync_gradients:
                lr_scheduler.step()
            optimizer.zero_grad()

        if accelerator.sync_gradients:
            global_step += 1
            logs = {"loss": train_loss, "lr": lr_scheduler.get_last_lr()[0], **result.metrics}
            accelerator.log(logs, step=global_step)
            if accelerator.is_main_process:
                _append_metrics(metrics_path, {"step": global_step, **logs})
            train_loss = 0.0
            progress_bar.update(1)
            progress_bar.set_postfix(loss=f"{logs['loss']:.4f}", lr=f"{logs['lr']:.2e}")

            if global_step % int(cfg.checkpoint.every_steps) == 0:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    _cleanup_checkpoints(output_dir, cfg.checkpoint.total_limit)
                    save_path = output_dir / f"checkpoint-{global_step}"
                    save_lora(unwrap_model(accelerator, student), save_path)
                    logger.info("Saved LoRA checkpoint to %s", save_path)

            if cfg.sample.enabled and global_step % int(cfg.sample.every_steps) == 0 and accelerator.is_main_process:
                sample_root = output_dir / "samples"
                baseline_dir = sample_root / "teacher_baseline"
                sample_epoch = global_step // int(cfg.sample.every_steps)
                epoch_dir = sample_root / f"epoch_{sample_epoch:04d}"
                series_dir = epoch_dir / f"step_{global_step:06d}"
                if sampling_pipelines is None:
                    sampling_pipelines = build_sampling_pipelines(
                        model_id=model_id,
                        teacher_transformer=teacher,
                        student_transformer=unwrap_model(accelerator, student),
                        dtype=dtype,
                        device=accelerator.device,
                    )
                if not teacher_baseline_done:
                    run_teacher_sampling(
                        pipeline=sampling_pipelines.teacher,
                        output_dir=baseline_dir,
                        prompts=list(cfg.sample.prompts),
                        seeds=list(cfg.sample.seeds),
                        height=cfg.sample.height,
                        width=cfg.sample.width,
                        teacher_steps=cfg.sample.teacher_steps,
                        guidance_scale=cfg.sample.guidance_scale,
                        negative_prompt=cfg.sample.negative_prompt,
                    )
                    teacher_baseline_done = True

                _copy_teacher_baselines(baseline_dir, series_dir)
                sampling_pipelines.student.transformer = unwrap_model(accelerator, student)
                run_student_sampling(
                    pipeline=sampling_pipelines.student,
                    output_dir=series_dir,
                    train_step=global_step,
                    prompts=list(cfg.sample.prompts),
                    seeds=list(cfg.sample.seeds),
                    height=cfg.sample.height,
                    width=cfg.sample.width,
                    student_step_counts=list(cfg.sample.student_step_counts),
                    guidance_scale=cfg.sample.guidance_scale,
                    negative_prompt=cfg.sample.negative_prompt,
                    make_gif=cfg.sample.gif,
                )

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_path = output_dir / "checkpoint-final"
        save_lora(unwrap_model(accelerator, student), final_path)
        logger.info("Saved final LoRA checkpoint to %s", final_path)
    accelerator.end_training()


if __name__ == "__main__":
    main()
