from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from time_distil.commoncanvas import CommonCanvasDataset, normalize_commoncanvas_subdirs

CACHE_VERSION = 2


def _per_sample_tensor_list(values: Any) -> list[Any]:
    if isinstance(values, torch.Tensor):
        if values.ndim <= 2:
            return [values.detach().cpu()]
        return [item.detach().cpu() for item in values.unbind(dim=0)]
    if isinstance(values, list):
        out: list[Any] = []
        for item in values:
            if isinstance(item, torch.Tensor):
                out.extend(_per_sample_tensor_list(item))
            else:
                out.append(item)
        return out
    return [values]


def _stack_or_keep_list(values: Any) -> Any:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu()
    if isinstance(values, list) and values and all(isinstance(v, torch.Tensor) for v in values):
        shapes = {tuple(v.shape) for v in values}
        if len(shapes) == 1:
            return torch.stack([v.detach().cpu() for v in values], dim=0)
        return [v.detach().cpu() for v in values]
    return values


def _concat_cached_chunks(chunks: list[Any]) -> Any:
    if not chunks:
        return torch.empty(0)
    if all(isinstance(chunk, torch.Tensor) for chunk in chunks):
        return torch.cat(chunks, dim=0)
    merged: list[Any] = []
    for chunk in chunks:
        if isinstance(chunk, list):
            merged.extend(chunk)
        elif isinstance(chunk, torch.Tensor) and chunk.ndim > 2:
            merged.extend([item.detach().cpu() for item in chunk.unbind(dim=0)])
        else:
            merged.append(chunk)
    return merged


def _select_index(value: Any, index: int) -> Any:
    if isinstance(value, torch.Tensor):
        return value[index]
    if isinstance(value, list):
        return value[index]
    raise TypeError(f"Unsupported cached tensor container: {type(value)!r}")


def write_commoncanvas_cache(
    *,
    dataset: CommonCanvasDataset,
    text_pipeline: Any,
    vae: Any,
    cache_dir: str | Path,
    model_id: str,
    dtype: str,
    max_sequence_length: int = 512,
    shard_size: int = 256,
    encode_batch_size: int = 4,
) -> dict[str, Any]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    shard_files: list[str] = []

    scale = float(getattr(vae.config, "scaling_factor", 1.0))
    shift = float(getattr(vae.config, "shift_factor", 0.0))

    for shard_index, offset in enumerate(range(0, len(dataset), int(shard_size))):
        ids: list[str] = []
        captions: list[str] = []
        prompt_chunks: list[Any] = []
        latent_chunks: list[torch.Tensor] = []
        rows = [dataset[row_index] for row_index in range(offset, min(offset + int(shard_size), len(dataset)))]

        for batch_offset in range(0, len(rows), int(encode_batch_size)):
            batch = rows[batch_offset : batch_offset + int(encode_batch_size)]
            batch_captions = [item["caption"] for item in batch]
            pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0).to(
                device=vae.device,
                dtype=vae.dtype,
            )
            with torch.no_grad():
                encoded = vae.encode(pixel_values).latent_dist.sample()
            latents = ((encoded - shift) * scale).detach().cpu()
            prompt_embeds, _ = text_pipeline.encode_prompt(
                batch_captions,
                do_classifier_free_guidance=False,
                negative_prompt=None,
                max_sequence_length=max_sequence_length,
            )
            ids.extend(item["sample_id"] for item in batch)
            captions.extend(batch_captions)
            latent_chunks.append(latents)
            prompt_chunks.append(_per_sample_tensor_list(prompt_embeds))

        shard = {
            "ids": ids,
            "captions": captions,
            "prompt_embeds": _concat_cached_chunks(prompt_chunks),
            "latents": torch.cat(latent_chunks, dim=0) if latent_chunks else torch.empty(0),
        }
        shard_name = f"commoncanvas_shard_{shard_index:05d}.pt"
        torch.save(shard, cache_path / shard_name)
        shard_files.append(shard_name)

    manifest = {
        "version": CACHE_VERSION,
        "model_id": model_id,
        "dtype": dtype,
        "max_sequence_length": int(max_sequence_length),
        "image_size": int(dataset.image_size),
        "dataset_id": str(dataset.dataset_id),
        "subdir": normalize_commoncanvas_subdirs(dataset.subdir),
        "max_shards": int(dataset.max_shards),
        "caption_field": str(dataset.caption_field),
        "num_samples": len(dataset),
        "shard_size": int(shard_size),
        "shards": shard_files,
    }
    (cache_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_manifest(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"CommonCanvas cache manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest(
    manifest: dict[str, Any],
    *,
    model_id: str,
    max_sequence_length: int,
    image_size: int,
    dataset_id: str,
    subdir: str | list[str] | tuple[str, ...],
) -> None:
    if manifest.get("version") != CACHE_VERSION:
        raise ValueError(f"Unsupported CommonCanvas cache version {manifest.get('version')}; expected {CACHE_VERSION}")
    if manifest.get("model_id") != model_id:
        raise ValueError(f"CommonCanvas cache model_id {manifest.get('model_id')!r} does not match {model_id!r}")
    if int(manifest.get("max_sequence_length", -1)) != int(max_sequence_length):
        raise ValueError("CommonCanvas cache max_sequence_length does not match training config")
    if int(manifest.get("image_size", -1)) != int(image_size):
        raise ValueError("CommonCanvas cache image_size does not match training config")
    if manifest.get("dataset_id") != dataset_id:
        raise ValueError("CommonCanvas cache dataset_id does not match training config")
    if manifest.get("subdir") != normalize_commoncanvas_subdirs(subdir):
        raise ValueError("CommonCanvas cache subdir does not match training config")


@dataclass
class CommonCanvasCacheDataset(Dataset):
    cache_dir: str | Path
    dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        self.manifest = load_manifest(self.cache_dir)
        self._index: list[tuple[str, int]] = []
        for shard_name in self.manifest["shards"]:
            shard = torch.load(self.cache_dir / shard_name, map_location="cpu", weights_only=False)
            for row in range(len(shard["ids"])):
                self._index.append((shard_name, row))
        self._loaded_shards: dict[str, dict[str, Any]] = {}

    def __len__(self) -> int:
        return len(self._index)

    def _load_shard(self, shard_name: str) -> dict[str, Any]:
        if shard_name not in self._loaded_shards:
            self._loaded_shards[shard_name] = torch.load(
                self.cache_dir / shard_name,
                map_location="cpu",
                weights_only=False,
            )
        return self._loaded_shards[shard_name]

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_name, row = self._index[index]
        shard = self._load_shard(shard_name)
        prompt_embeds = _select_index(shard["prompt_embeds"], row)
        latents = shard["latents"][row]
        if self.dtype is not None:
            if isinstance(prompt_embeds, torch.Tensor):
                prompt_embeds = prompt_embeds.to(dtype=self.dtype)
            if isinstance(latents, torch.Tensor):
                latents = latents.to(dtype=self.dtype)
        return {
            "sample_id": shard["ids"][row],
            "caption": shard["captions"][row],
            "prompt_embeds": prompt_embeds,
            "latents": latents,
        }


def collate_commoncanvas_cache(batch: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_embeds = [item["prompt_embeds"] for item in batch]
    can_stack = all(isinstance(item, torch.Tensor) for item in prompt_embeds)
    if can_stack:
        shapes = {tuple(item.shape) for item in prompt_embeds}
        can_stack = len(shapes) == 1
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "caption": [item["caption"] for item in batch],
        "prompt_embeds": torch.stack(prompt_embeds, dim=0) if can_stack else prompt_embeds,
        "latents": torch.stack([item["latents"] for item in batch], dim=0),
    }
