from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from diffusers import ZImagePipeline
from torchvision import transforms
from torchvision.models import Inception_V3_Weights, inception_v3

from time_distil.commoncanvas_cache import CommonCanvasCacheDataset, load_manifest
from time_distil.config import torch_dtype
from time_distil.models import load_vae


DEFAULT_MODEL_ID = "Tongyi-MAI/Z-Image"
DEFAULT_OUTPUTS_DIR = "experiments/fm_tube_suite/outputs_night/short"
DEFAULT_CACHE_DIR = "commoncanvas_cache/fm_tube_suite_short_night"
DEFAULT_EVAL_DIR = "experiments/fm_tube_suite/eval_outputs_night_step125"
DEFAULT_STEPS = list(range(8, 25, 2))
REFERENCE_STEPS = 24
DEFAULT_CLIP_MODEL = "openai/clip-vit-large-patch14"
INCEPTION_IMAGE_SIZE = 299
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class SampleRecord:
    index: int
    sample_id: str
    prompt: str
    latent: torch.Tensor


@dataclass(frozen=True)
class ModelSpec:
    model_key: str
    display_name: str
    lora_path: str | None
    has_lora: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Z-Image evaluation batches for checkpoint-125 and compute FID/CLIP-style metrics."
    )
    parser.add_argument("--mode", choices=["generate", "metrics", "aggregate", "all"], default="all")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--eval-dir", default=DEFAULT_EVAL_DIR)
    parser.add_argument("--checkpoint-step", type=int, default=125)
    parser.add_argument("--num-prompts", type=int, default=256)
    parser.add_argument("--selection-seed", type=int, default=17)
    parser.add_argument("--steps", type=int, nargs="+", default=DEFAULT_STEPS)
    parser.add_argument("--reference-steps", type=int, default=REFERENCE_STEPS)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--metrics-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--clip-model-id", default=DEFAULT_CLIP_MODEL)
    parser.add_argument("--clip-image-size", type=int, default=224)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--skip-inception", action="store_true")
    parser.add_argument("--save-real-images", action="store_true")
    parser.add_argument("--base-only", action="store_true")
    return parser.parse_args()


def rank0_print(*args: Any) -> None:
    if get_rank() == 0:
        print(*args, flush=True)


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def init_distributed() -> tuple[int, int, int]:
    rank = get_rank()
    world_size = get_world_size()
    local_rank = get_local_rank()
    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    return rank, world_size, local_rank


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def maybe_compile_module(module: torch.nn.Module, enabled: bool, mode: str) -> torch.nn.Module:
    if not enabled:
        return module
    return torch.compile(module, backend="inductor", mode=mode, dynamic=True, fullgraph=False)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_model_key(value: str) -> str:
    return value.replace("/", "__").replace(" ", "_")


def sanitize_prompt(prompt: str) -> str:
    text = str(prompt or "").strip()
    if "<|im_start|>" not in text and "<|im_end|>" not in text:
        return text
    lines = [line.strip() for line in text.splitlines()]
    cleaned: list[str] = []
    capture = False
    for line in lines:
        if line == "<|im_start|>user":
            capture = True
            continue
        if line == "<|im_start|>assistant":
            capture = False
            break
        line = line.replace("<|im_end|>", "").strip()
        if not line:
            continue
        if capture and line:
            cleaned.append(line)
    if cleaned:
        return " ".join(cleaned).strip()
    text = text.replace("<|im_start|>user", "")
    text = text.replace("<|im_start|>assistant", "")
    text = text.replace("<|im_end|>", "")
    return " ".join(text.split()).strip()


def discover_models(outputs_dir: Path, checkpoint_step: int, base_only: bool) -> list[ModelSpec]:
    models = [ModelSpec(model_key="base", display_name="base", lora_path=None, has_lora=False)]
    if base_only:
        return models
    checkpoint_name = f"checkpoint-{checkpoint_step}"
    for method_dir in sorted(path for path in outputs_dir.iterdir() if path.is_dir()):
        lora_path = method_dir / checkpoint_name / "pytorch_lora_weights.safetensors"
        if lora_path.exists():
            models.append(
                ModelSpec(
                    model_key=sanitize_model_key(method_dir.name),
                    display_name=method_dir.name,
                    lora_path=str(lora_path),
                    has_lora=True,
                )
            )
    if len(models) == 1:
        raise FileNotFoundError(f"No checkpoint-{checkpoint_step} LoRA weights found under {outputs_dir}")
    return models


def select_samples(cache_dir: Path, num_prompts: int, selection_seed: int) -> list[SampleRecord]:
    dataset = CommonCanvasCacheDataset(cache_dir)
    if num_prompts > len(dataset):
        raise ValueError(f"Requested {num_prompts} prompts, but cache only contains {len(dataset)} samples")
    generator = random.Random(selection_seed)
    indices = list(range(len(dataset)))
    generator.shuffle(indices)
    selected_indices = sorted(indices[:num_prompts])
    records: list[SampleRecord] = []
    for output_index, dataset_index in enumerate(selected_indices):
        row = dataset[dataset_index]
        records.append(
            SampleRecord(
                index=output_index,
                sample_id=str(row["sample_id"]),
                prompt=sanitize_prompt(str(row["caption"])),
                latent=row["latents"].detach().cpu(),
            )
        )
    return records


def load_selected_prompts(eval_dir: Path, cache_dir: Path) -> list[SampleRecord] | None:
    path = eval_dir / "selected_prompts.csv"
    if not path.exists():
        return None
    dataset = CommonCanvasCacheDataset(cache_dir)
    by_sample_id: dict[str, dict[str, Any]] = {}
    for idx in range(len(dataset)):
        row = dataset[idx]
        by_sample_id[str(row["sample_id"])] = row
    records: list[SampleRecord] = []
    frame = pd.read_csv(path)
    for row in frame.to_dict(orient="records"):
        sample_id = str(row["sample_id"])
        cached = by_sample_id.get(sample_id)
        if cached is None:
            raise KeyError(f"Sample id {sample_id!r} from {path} not found in cache {cache_dir}")
        records.append(
            SampleRecord(
                index=int(row["index"]),
                sample_id=sample_id,
                prompt=sanitize_prompt(str(row["prompt"])),
                latent=cached["latents"].detach().cpu(),
            )
        )
    records.sort(key=lambda item: item.index)
    return records


def write_selected_prompts(eval_dir: Path, samples: list[SampleRecord], *, overwrite: bool) -> None:
    path = eval_dir / "selected_prompts.csv"
    if path.exists() and not overwrite:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "sample_id", "prompt"])
        writer.writeheader()
        for record in samples:
            writer.writerow({"index": record.index, "sample_id": record.sample_id, "prompt": record.prompt})


def write_manifest(eval_dir: Path, payload: dict[str, Any], *, overwrite: bool) -> None:
    path = eval_dir / "run_manifest.json"
    if path.exists() and not overwrite:
        return
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def image_transform(size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
        ]
    )


def decode_real_images(
    *,
    vae,
    samples: list[SampleRecord],
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[Image.Image]:
    out: list[Image.Image] = []
    scale = float(getattr(vae.config, "scaling_factor", 1.0))
    shift = float(getattr(vae.config, "shift_factor", 0.0))
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        latents = torch.stack([item.latent for item in batch], dim=0).to(device=device, dtype=dtype)
        latents = (latents / scale) + shift
        with torch.no_grad():
            decoded = vae.decode(latents, return_dict=False)[0]
        decoded = (decoded / 2 + 0.5).clamp(0, 1).float().cpu()
        for tensor in decoded:
            array = (tensor.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            out.append(Image.fromarray(array))
    return out


def maybe_save_real_images(eval_dir: Path, samples: list[SampleRecord], images: list[Image.Image], overwrite: bool) -> None:
    if not images:
        return
    image_dir = ensure_dir(eval_dir / "real_images")
    for record, image in zip(samples, images):
        target = image_dir / f"{record.index:05d}_{record.sample_id}.png"
        if target.exists() and not overwrite:
            continue
        image.save(target)


def build_pipeline(
    model_id: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    compile_transformer: bool,
    compile_mode: str,
) -> ZImagePipeline:
    pipe = ZImagePipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    pipe.transformer = maybe_compile_module(pipe.transformer, compile_transformer, compile_mode)
    return pipe


def model_output_dir(eval_dir: Path, model_key: str, step_count: int) -> Path:
    return eval_dir / "generated" / model_key / f"step_{step_count:02d}"


def load_or_switch_lora(pipe: ZImagePipeline, spec: ModelSpec) -> None:
    pipe.unload_lora_weights()
    if spec.lora_path is None:
        return
    adapter_name = spec.model_key
    pipe.load_lora_weights(spec.lora_path, adapter_name=adapter_name)
    pipe.set_adapters(adapter_name)


def shard_samples(samples: list[SampleRecord], rank: int, world_size: int) -> list[SampleRecord]:
    return [record for idx, record in enumerate(samples) if idx % world_size == rank]


def image_already_generated(target_dir: Path, record: SampleRecord) -> bool:
    return (target_dir / f"{record.index:05d}_{record.sample_id}.png").exists()


def save_generated_batch(target_dir: Path, batch: list[SampleRecord], images: list[Image.Image]) -> None:
    for record, image in zip(batch, images):
        image.save(target_dir / f"{record.index:05d}_{record.sample_id}.png")


def generate_for_model(
    *,
    pipe: ZImagePipeline,
    spec: ModelSpec,
    samples: list[SampleRecord],
    eval_dir: Path,
    steps: list[int],
    reference_steps: int,
    batch_size: int,
    seed: int,
    guidance_scale: float,
    negative_prompt: str,
    height: int,
    width: int,
    overwrite: bool,
    rank: int,
    world_size: int,
) -> None:
    load_or_switch_lora(pipe, spec)
    local_samples = shard_samples(samples, rank, world_size)
    all_steps = sorted(set(steps + [reference_steps]))
    for step_count in all_steps:
        target_dir = ensure_dir(model_output_dir(eval_dir, spec.model_key, step_count))
        pending: list[SampleRecord] = []
        for record in local_samples:
            if overwrite or not image_already_generated(target_dir, record):
                pending.append(record)
        if not pending:
            continue
        rank0_print(f"[generate] {spec.display_name} step={step_count} pending={len(pending)}")
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            prompts = [item.prompt for item in batch]
            generators = [
                torch.Generator(device=pipe.device).manual_seed(seed + step_count * 100000 + item.index) for item in batch
            ]
            with torch.inference_mode():
                result = pipe(
                    prompt=prompts,
                    negative_prompt=negative_prompt if negative_prompt else None,
                    num_inference_steps=int(step_count),
                    guidance_scale=guidance_scale,
                    height=height,
                    width=width,
                    generator=generators,
                )
            save_generated_batch(target_dir, batch, result.images)


def load_image_paths(image_dir: Path) -> list[Path]:
    paths = [path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS]
    paths.sort()
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    return paths


class InceptionFeatureExtractor(torch.nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        weights = Inception_V3_Weights.IMAGENET1K_V1
        model = inception_v3(weights=weights, transform_input=False)
        model.fc = torch.nn.Identity()
        model.eval()
        self.model = model.to(device)
        self.device = device
        self.transform = image_transform(INCEPTION_IMAGE_SIZE)

    @torch.inference_mode()
    def encode(self, images: list[Image.Image], batch_size: int) -> np.ndarray:
        outputs: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            tensor = torch.stack([self.transform(image.convert("RGB")) for image in batch], dim=0).to(self.device)
            tensor = tensor * 2 - 1
            feats = self.model(tensor).float().cpu().numpy()
            outputs.append(feats)
        return np.concatenate(outputs, axis=0)


class ClipFeatureExtractor:
    def __init__(self, model_id: str, device: torch.device, image_size: int) -> None:
        from transformers import AutoProcessor, CLIPModel

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(device)
        self.model.eval()
        self.device = device
        self.image_size = image_size

    @staticmethod
    def _unwrap_features(output: Any, preferred_attr: str) -> torch.Tensor:
        if isinstance(output, torch.Tensor):
            return output
        if hasattr(output, preferred_attr):
            value = getattr(output, preferred_attr)
            if isinstance(value, torch.Tensor):
                return value
        if hasattr(output, "pooler_output") and isinstance(output.pooler_output, torch.Tensor):
            return output.pooler_output
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            return output[0]
        raise TypeError(f"Unsupported CLIP output type: {type(output)!r}")

    @torch.inference_mode()
    def encode_images(self, images: list[Image.Image], batch_size: int) -> np.ndarray:
        outputs: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch = [image.convert("RGB").resize((self.image_size, self.image_size), Image.BICUBIC) for image in images[start : start + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            feats = self._unwrap_features(self.model.get_image_features(**inputs), "image_embeds")
            feats = F.normalize(feats.float(), dim=-1).cpu().numpy()
            outputs.append(feats)
        return np.concatenate(outputs, axis=0)

    def encode(self, images: list[Image.Image], batch_size: int) -> np.ndarray:
        return self.encode_images(images, batch_size)

    @torch.inference_mode()
    def encode_texts(self, texts: list[str], batch_size: int) -> np.ndarray:
        outputs: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            inputs = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True)
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
            feats = self._unwrap_features(self.model.get_text_features(**inputs), "text_embeds")
            feats = F.normalize(feats.float(), dim=-1).cpu().numpy()
            outputs.append(feats)
        return np.concatenate(outputs, axis=0)


def load_images(paths: list[Path]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def covariance(features: np.ndarray) -> np.ndarray:
    if features.shape[0] < 2:
        return np.eye(features.shape[1], dtype=np.float64)
    return np.cov(features, rowvar=False)


def sqrt_trace_product(cov_a: np.ndarray, cov_b: np.ndarray) -> float:
    product = cov_a @ cov_b
    eigenvalues = np.linalg.eigvals(product)
    eigenvalues = np.real(eigenvalues)
    eigenvalues = np.clip(eigenvalues, a_min=0.0, a_max=None)
    return float(np.sum(np.sqrt(eigenvalues)))


def compute_fid(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    real_features = real_features.astype(np.float64, copy=False)
    fake_features = fake_features.astype(np.float64, copy=False)
    mu_real = real_features.mean(axis=0)
    mu_fake = fake_features.mean(axis=0)
    cov_real = covariance(real_features)
    cov_fake = covariance(fake_features)
    mean_term = np.square(mu_real - mu_fake).sum()
    trace_term = np.trace(cov_real) + np.trace(cov_fake) - 2.0 * sqrt_trace_product(cov_real, cov_fake)
    return float(np.real(mean_term + trace_term))


def polynomial_mmd(x: np.ndarray, y: np.ndarray, degree: int = 3, gamma: float | None = None, coef0: float = 1.0) -> float:
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    k_xx = (gamma * x @ x.T + coef0) ** degree
    k_yy = (gamma * y @ y.T + coef0) ** degree
    k_xy = (gamma * x @ y.T + coef0) ** degree
    n = x.shape[0]
    m = y.shape[0]
    sum_xx = (k_xx.sum() - np.trace(k_xx)) / max(n * (n - 1), 1)
    sum_yy = (k_yy.sum() - np.trace(k_yy)) / max(m * (m - 1), 1)
    sum_xy = k_xy.mean()
    return float(sum_xx + sum_yy - 2.0 * sum_xy)


def compute_kid(real_features: np.ndarray, fake_features: np.ndarray, subsets: int = 50, subset_size: int = 100) -> float:
    rng = np.random.default_rng(0)
    count = min(len(real_features), len(fake_features), subset_size)
    if count < 4:
        return float("nan")
    values = []
    for _ in range(subsets):
        real_idx = rng.choice(len(real_features), size=count, replace=False)
        fake_idx = rng.choice(len(fake_features), size=count, replace=False)
        values.append(polynomial_mmd(real_features[real_idx], fake_features[fake_idx]))
    return float(np.mean(values))


def compute_cosine_alignment(image_features: np.ndarray, text_features: np.ndarray) -> float:
    return float(np.sum(image_features * text_features, axis=1).mean())


def compute_diversity(image_features: np.ndarray) -> float:
    if len(image_features) < 2:
        return 0.0
    normalized = image_features / np.clip(np.linalg.norm(image_features, axis=1, keepdims=True), a_min=1e-8, a_max=None)
    summed = normalized.sum(axis=0)
    mean_pairwise_similarity = (np.dot(summed, summed) - len(normalized)) / (len(normalized) * (len(normalized) - 1))
    return float(1.0 - mean_pairwise_similarity)


def pil_to_numpy_float(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def compute_psnr(images_a: list[Image.Image], images_b: list[Image.Image]) -> float:
    values = []
    for image_a, image_b in zip(images_a, images_b):
        a = pil_to_numpy_float(image_a)
        b = pil_to_numpy_float(image_b)
        mse = float(np.mean(np.square(a - b)))
        if mse <= 1e-12:
            values.append(100.0)
        else:
            values.append(10.0 * math.log10(1.0 / mse))
    return float(np.mean(values))


def compute_ssim(images_a: list[Image.Image], images_b: list[Image.Image]) -> float:
    values = []
    c1 = 0.01**2
    c2 = 0.03**2
    for image_a, image_b in zip(images_a, images_b):
        a = pil_to_numpy_float(image_a)
        b = pil_to_numpy_float(image_b)
        mu_a = a.mean(axis=(0, 1))
        mu_b = b.mean(axis=(0, 1))
        var_a = a.var(axis=(0, 1))
        var_b = b.var(axis=(0, 1))
        cov_ab = ((a - mu_a) * (b - mu_b)).mean(axis=(0, 1))
        numerator = (2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)
        denominator = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
        values.append(float((numerator / np.clip(denominator, a_min=1e-8, a_max=None)).mean()))
    return float(np.mean(values))


def feature_cache_path(cache_dir: Path, namespace: str, set_name: str) -> Path:
    return cache_dir / namespace / f"{sanitize_model_key(set_name)}.npy"


def maybe_load_cached_array(path: Path) -> np.ndarray | None:
    if path.exists():
        return np.load(path)
    return None


def save_cached_array(path: Path, value: np.ndarray) -> None:
    ensure_dir(path.parent)
    np.save(path, value)


def load_text_features(cache_dir: Path, extractor: ClipFeatureExtractor, prompts: list[str], batch_size: int) -> np.ndarray:
    path = feature_cache_path(cache_dir, "clip_text", "selected_prompts")
    cached = maybe_load_cached_array(path)
    if cached is not None:
        return cached
    value = extractor.encode_texts(prompts, batch_size=batch_size)
    save_cached_array(path, value)
    return value


def ensure_real_feature_cache(
    *,
    eval_dir: Path,
    samples: list[SampleRecord],
    model_id: str,
    dtype: torch.dtype,
    metrics_batch_size: int,
    skip_inception: bool,
    clip_extractor: ClipFeatureExtractor | None,
    save_real_images: bool,
) -> dict[str, np.ndarray]:
    cache_dir = ensure_dir(eval_dir / "feature_cache")
    device = torch.device("cuda", get_local_rank()) if torch.cuda.is_available() else torch.device("cpu")
    arrays: dict[str, np.ndarray] = {}
    vae = load_vae(model_id, dtype=dtype).to(device)
    real_images = decode_real_images(vae=vae, samples=samples, batch_size=max(1, metrics_batch_size // 4), dtype=dtype, device=device)
    if save_real_images:
        maybe_save_real_images(eval_dir, samples, real_images, overwrite=False)
    if not skip_inception:
        inception_path = feature_cache_path(cache_dir, "inception", "real_images")
        features = maybe_load_cached_array(inception_path)
        if features is None:
            features = InceptionFeatureExtractor(device).encode(real_images, batch_size=metrics_batch_size)
            save_cached_array(inception_path, features)
        arrays["real_inception"] = features
    if clip_extractor is not None:
        clip_path = feature_cache_path(cache_dir, "clip_image", "real_images")
        features = maybe_load_cached_array(clip_path)
        if features is None:
            features = clip_extractor.encode_images(real_images, batch_size=metrics_batch_size)
            save_cached_array(clip_path, features)
        arrays["real_clip"] = features
    del vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return arrays


def load_image_feature_set(
    *,
    image_dir: Path,
    cache_dir: Path,
    namespace: str,
    set_name: str,
    extractor: Any,
    metrics_batch_size: int,
) -> np.ndarray:
    cache_path = feature_cache_path(cache_dir, namespace, set_name)
    cached = maybe_load_cached_array(cache_path)
    if cached is not None:
        return cached
    paths = load_image_paths(image_dir)
    images = load_images(paths)
    features = extractor.encode(images, batch_size=metrics_batch_size)
    save_cached_array(cache_path, features)
    return features


def load_image_set(image_dir: Path) -> list[Image.Image]:
    return load_images(load_image_paths(image_dir))


def build_metrics_rows(
    *,
    eval_dir: Path,
    samples: list[SampleRecord],
    models: list[ModelSpec],
    steps: list[int],
    reference_steps: int,
    prompts: list[str],
    metrics_batch_size: int,
    skip_inception: bool,
    skip_clip: bool,
    clip_model_id: str,
    clip_image_size: int,
    model_id: str,
    dtype: torch.dtype,
    save_real_images: bool,
) -> pd.DataFrame:
    device = torch.device("cuda", get_local_rank()) if torch.cuda.is_available() else torch.device("cpu")
    cache_dir = ensure_dir(eval_dir / "feature_cache")
    inception_extractor: InceptionFeatureExtractor | None = None
    inception_error: str | None = None
    if not skip_inception:
        try:
            inception_extractor = InceptionFeatureExtractor(device)
        except Exception as exc:  # pragma: no cover - environment-dependent
            inception_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"Inception metrics are disabled: {inception_error}")
    clip_extractor: ClipFeatureExtractor | None = None
    clip_error: str | None = None
    if not skip_clip:
        try:
            clip_extractor = ClipFeatureExtractor(clip_model_id, device=device, image_size=clip_image_size)
        except Exception as exc:  # pragma: no cover - environment-dependent
            clip_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(f"CLIP metrics are disabled: {clip_error}")
    real_feature_cache = ensure_real_feature_cache(
        eval_dir=eval_dir,
        samples=samples,
        model_id=model_id,
        dtype=dtype,
        metrics_batch_size=metrics_batch_size,
        skip_inception=inception_extractor is None,
        clip_extractor=clip_extractor,
        save_real_images=save_real_images,
    )
    text_features = None
    if clip_extractor is not None:
        text_features = load_text_features(cache_dir, clip_extractor, prompts, batch_size=metrics_batch_size)
    base_reference_dir = model_output_dir(eval_dir, "base", reference_steps)
    base_reference_images = load_image_set(base_reference_dir)
    base_reference_clip = None
    if clip_extractor is not None:
        base_reference_clip = load_image_feature_set(
            image_dir=base_reference_dir,
            cache_dir=cache_dir,
            namespace="clip_image",
            set_name=f"base_step_{reference_steps:02d}",
            extractor=clip_extractor,
            metrics_batch_size=metrics_batch_size,
        )
    rows: list[dict[str, Any]] = []
    for spec in models:
        for step_count in sorted(set(steps + [reference_steps])):
            image_dir = model_output_dir(eval_dir, spec.model_key, step_count)
            if not image_dir.exists():
                continue
            record: dict[str, Any] = {
                "model_key": spec.model_key,
                "model_name": spec.display_name,
                "has_lora": spec.has_lora,
                "num_inference_steps": int(step_count),
                "image_dir": str(image_dir),
                "num_images": len(load_image_paths(image_dir)),
                "clip_model_id": clip_model_id if clip_extractor is not None else None,
                "clip_error": clip_error,
                "inception_error": inception_error,
            }
            generated_images = None
            if inception_extractor is not None and "real_inception" in real_feature_cache:
                fake_features = load_image_feature_set(
                    image_dir=image_dir,
                    cache_dir=cache_dir,
                    namespace="inception",
                    set_name=f"{spec.model_key}_step_{step_count:02d}",
                    extractor=inception_extractor,
                    metrics_batch_size=metrics_batch_size,
                )
                record["fid_real"] = compute_fid(real_feature_cache["real_inception"], fake_features)
                record["kid_real"] = compute_kid(real_feature_cache["real_inception"], fake_features)
            else:
                record["fid_real"] = np.nan
                record["kid_real"] = np.nan
            if clip_extractor is not None and text_features is not None and base_reference_clip is not None:
                clip_features = load_image_feature_set(
                    image_dir=image_dir,
                    cache_dir=cache_dir,
                    namespace="clip_image",
                    set_name=f"{spec.model_key}_step_{step_count:02d}",
                    extractor=clip_extractor,
                    metrics_batch_size=metrics_batch_size,
                )
                record["clip_text_mean"] = compute_cosine_alignment(clip_features, text_features)
                record["clip_ref_mean"] = compute_cosine_alignment(clip_features, base_reference_clip)
                record["clip_diversity"] = compute_diversity(clip_features)
            else:
                record["clip_text_mean"] = np.nan
                record["clip_ref_mean"] = np.nan
                record["clip_diversity"] = np.nan
            generated_images = load_image_set(image_dir)
            record["psnr_ref_mean"] = compute_psnr(generated_images, base_reference_images)
            record["ssim_ref_mean"] = compute_ssim(generated_images, base_reference_images)
            rows.append(record)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def write_metrics_csvs(eval_dir: Path, frame: pd.DataFrame) -> None:
    metrics_csv = eval_dir / "metrics_per_model_step.csv"
    frame.sort_values(["has_lora", "model_name", "num_inference_steps"]).to_csv(metrics_csv, index=False)


def aggregate_step_averages(frame: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
    outputs = []
    groups = {
        "all_models": frame,
        "lora_only": frame[frame["has_lora"]],
    }
    for group_name, group_frame in groups.items():
        if group_frame.empty:
            continue
        averaged = group_frame.groupby("num_inference_steps", as_index=False)[numeric_cols].mean(numeric_only=True)
        averaged.insert(0, "group", group_name)
        outputs.append(averaged)
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def aggregate_overall_ranking(frame: pd.DataFrame) -> pd.DataFrame:
    metric_directions = {
        "fid_real": "lower",
        "kid_real": "lower",
        "clip_text_mean": "higher",
        "clip_ref_mean": "higher",
        "clip_diversity": "higher",
        "psnr_ref_mean": "higher",
        "ssim_ref_mean": "higher",
    }
    usable = frame.copy()
    for metric, direction in metric_directions.items():
        if metric not in usable.columns:
            continue
        ascending = direction == "lower"
        usable[f"rank_{metric}"] = usable[metric].rank(method="average", ascending=ascending, na_option="bottom")
    rank_cols = [col for col in usable.columns if col.startswith("rank_")]
    usable["overall_rank_score"] = usable[rank_cols].mean(axis=1, skipna=True)
    usable["overall_rank"] = usable["overall_rank_score"].rank(method="average", ascending=True)
    columns = [
        "overall_rank",
        "overall_rank_score",
        "model_key",
        "model_name",
        "has_lora",
        "num_inference_steps",
        "fid_real",
        "kid_real",
        "clip_text_mean",
        "clip_ref_mean",
        "clip_diversity",
        "psnr_ref_mean",
        "ssim_ref_mean",
    ] + rank_cols
    return usable[columns].sort_values(["overall_rank", "overall_rank_score", "model_name", "num_inference_steps"])


def run_generation(args: argparse.Namespace, eval_dir: Path, samples: list[SampleRecord], models: list[ModelSpec]) -> None:
    rank, world_size, local_rank = get_rank(), get_world_size(), get_local_rank()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    dtype = torch_dtype(args.dtype)
    pipe = build_pipeline(
        args.model_id,
        dtype=dtype,
        device=device,
        compile_transformer=bool(args.compile),
        compile_mode=args.compile_mode,
    )
    for spec in models:
        generate_for_model(
            pipe=pipe,
            spec=spec,
            samples=samples,
            eval_dir=eval_dir,
            steps=sorted(set(int(step) for step in args.steps)),
            reference_steps=int(args.reference_steps),
            batch_size=int(args.batch_size),
            seed=int(args.seed),
            guidance_scale=float(args.guidance_scale),
            negative_prompt=str(args.negative_prompt),
            height=int(args.height),
            width=int(args.width),
            overwrite=bool(args.overwrite),
            rank=rank,
            world_size=world_size,
        )
        barrier()
def run_metrics(args: argparse.Namespace, eval_dir: Path, models: list[ModelSpec], samples: list[SampleRecord]) -> pd.DataFrame:
    prompts = [item.prompt for item in samples]
    frame = build_metrics_rows(
        eval_dir=eval_dir,
        samples=samples,
        models=models,
        steps=sorted(set(int(step) for step in args.steps)),
        reference_steps=int(args.reference_steps),
        prompts=prompts,
        metrics_batch_size=int(args.metrics_batch_size),
        skip_inception=bool(args.skip_inception),
        skip_clip=bool(args.skip_clip),
        clip_model_id=str(args.clip_model_id),
        clip_image_size=int(args.clip_image_size),
        model_id=str(args.model_id),
        dtype=torch_dtype(args.dtype),
        save_real_images=bool(args.save_real_images),
    )
    write_metrics_csvs(eval_dir, frame)
    return frame


def run_aggregate(eval_dir: Path, frame: pd.DataFrame | None = None) -> None:
    if frame is None:
        metrics_csv = eval_dir / "metrics_per_model_step.csv"
        if not metrics_csv.exists():
            raise FileNotFoundError(f"Metrics CSV not found: {metrics_csv}")
        frame = pd.read_csv(metrics_csv)
    step_frame = aggregate_step_averages(frame)
    ranking_frame = aggregate_overall_ranking(frame)
    step_frame.to_csv(eval_dir / "metrics_step_averages.csv", index=False)
    ranking_frame.to_csv(eval_dir / "metrics_overall_ranking.csv", index=False)


def main() -> None:
    args = parse_args()
    init_distributed()
    eval_dir = ensure_dir(Path(args.eval_dir))
    cache_dir = Path(args.cache_dir)
    outputs_dir = Path(args.outputs_dir)
    manifest = load_manifest(cache_dir)
    samples = None if bool(args.overwrite) else load_selected_prompts(eval_dir, cache_dir)
    if samples is None:
        samples = select_samples(cache_dir, num_prompts=int(args.num_prompts), selection_seed=int(args.selection_seed))
    models = discover_models(outputs_dir, checkpoint_step=int(args.checkpoint_step), base_only=bool(args.base_only))
    write_selected_prompts(eval_dir, samples, overwrite=bool(args.overwrite))
    write_manifest(
        eval_dir,
        {
            "model_id": args.model_id,
            "cache_manifest": manifest,
            "outputs_dir": str(outputs_dir),
            "eval_dir": str(eval_dir),
            "checkpoint_step": int(args.checkpoint_step),
            "num_prompts": int(args.num_prompts),
            "selection_seed": int(args.selection_seed),
            "seed": int(args.seed),
            "steps": [int(step) for step in sorted(set(args.steps))],
            "reference_steps": int(args.reference_steps),
            "guidance_scale": float(args.guidance_scale),
            "negative_prompt": str(args.negative_prompt),
            "height": int(args.height),
            "width": int(args.width),
            "models": [spec.__dict__ for spec in models],
        },
        overwrite=bool(args.overwrite),
    )
    if args.mode in {"generate", "all"}:
        run_generation(args, eval_dir, samples, models)
    frame: pd.DataFrame | None = None
    barrier()
    if get_rank() == 0 and args.mode in {"metrics", "all"}:
        frame = run_metrics(args, eval_dir, models, samples)
    if get_rank() == 0 and args.mode in {"aggregate", "all"}:
        run_aggregate(eval_dir, frame)
        rank0_print(f"[done] results written to {eval_dir}")
    barrier()
    cleanup_distributed()


if __name__ == "__main__":
    main()
