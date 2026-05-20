from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import Dataset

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


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc


def select_caption_records(
    metadata_path: str | Path,
    caption_field: str = "caption",
    id_field: str | None = None,
    max_captions: int | None = None,
    seed: int = 0,
) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for index, row in enumerate(_read_jsonl(Path(metadata_path))):
        if caption_field not in row:
            continue
        caption = row[caption_field]
        if isinstance(caption, list):
            caption = caption[0] if caption else ""
        caption = str(caption).strip()
        if not caption:
            continue
        sample_id = row.get(id_field) if id_field else row.get("id", row.get("file_name", index))
        records.append({"id": str(sample_id), "caption": caption})

    rng = random.Random(seed)
    rng.shuffle(records)
    if max_captions is not None:
        records = records[: int(max_captions)]
    records.sort(key=lambda item: item["id"])
    return records


def captions_checksum(records: list[dict[str, str]]) -> str:
    h = hashlib.sha256()
    for item in records:
        h.update(item["id"].encode("utf-8"))
        h.update(b"\0")
        h.update(item["caption"].encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _stack_or_keep_list(values: Any) -> Any:
    if isinstance(values, torch.Tensor):
        return values.detach().cpu()
    if isinstance(values, list) and values and all(isinstance(v, torch.Tensor) for v in values):
        shapes = {tuple(v.shape) for v in values}
        if len(shapes) == 1:
            return torch.stack([v.detach().cpu() for v in values], dim=0)
        return [v.detach().cpu() for v in values]
    return values


def write_text_cache(
    records: list[dict[str, str]],
    pipeline: Any,
    cache_dir: str | Path,
    model_id: str,
    dtype: str,
    max_sequence_length: int = 512,
    shard_size: int = 1024,
    encode_batch_size: int = 8,
    caption_field: str = "caption",
    max_captions: int | None = None,
    seed: int = 0,
    include_negative: bool = False,
    negative_prompt: str = "",
) -> dict[str, Any]:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    shard_files: list[str] = []

    for shard_index, offset in enumerate(range(0, len(records), shard_size)):
        shard_records = records[offset : offset + shard_size]
        ids: list[str] = []
        captions: list[str] = []
        prompt_chunks: list[Any] = []
        negative_chunks: list[Any] = []
        for batch_offset in range(0, len(shard_records), encode_batch_size):
            batch = shard_records[batch_offset : batch_offset + encode_batch_size]
            batch_captions = [item["caption"] for item in batch]
            prompt_embeds, negative_prompt_embeds = pipeline.encode_prompt(
                batch_captions,
                do_classifier_free_guidance=include_negative,
                negative_prompt=[negative_prompt] * len(batch_captions) if include_negative else None,
                max_sequence_length=max_sequence_length,
            )
            ids.extend(item["id"] for item in batch)
            captions.extend(batch_captions)
            prompt_chunks.append(_per_sample_tensor_list(prompt_embeds))
            if include_negative:
                negative_chunks.append(_per_sample_tensor_list(negative_prompt_embeds))

        shard: dict[str, Any] = {"ids": ids, "captions": captions}
        shard["prompt_embeds"] = _concat_cached_chunks(prompt_chunks)
        if include_negative:
            shard["negative_prompt_embeds"] = _concat_cached_chunks(negative_chunks)
        shard_name = f"text_shard_{shard_index:05d}.pt"
        torch.save(shard, cache_path / shard_name)
        shard_files.append(shard_name)

    manifest = {
        "version": CACHE_VERSION,
        "model_id": model_id,
        "dtype": dtype,
        "max_sequence_length": int(max_sequence_length),
        "caption_field": caption_field,
        "max_captions": max_captions,
        "seed": int(seed),
        "shard_size": int(shard_size),
        "num_captions": len(records),
        "include_negative": bool(include_negative),
        "negative_prompt": negative_prompt,
        "checksum": captions_checksum(records),
        "shards": shard_files,
    }
    (cache_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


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


def load_manifest(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Text cache manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest(manifest: dict[str, Any], *, model_id: str, max_sequence_length: int) -> None:
    if manifest.get("version") != CACHE_VERSION:
        raise ValueError(f"Unsupported text cache version {manifest.get('version')}; expected {CACHE_VERSION}")
    if manifest.get("model_id") != model_id:
        raise ValueError(f"Text cache model_id {manifest.get('model_id')!r} does not match {model_id!r}")
    if int(manifest.get("max_sequence_length", -1)) != int(max_sequence_length):
        raise ValueError("Text cache max_sequence_length does not match training config")


def _select_index(value: Any, index: int) -> Any:
    if isinstance(value, torch.Tensor):
        return value[index]
    if isinstance(value, list):
        return value[index]
    raise TypeError(f"Unsupported cached tensor container: {type(value)!r}")


@dataclass
class TextCacheDataset(Dataset):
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
                self.cache_dir / shard_name, map_location="cpu", weights_only=False
            )
        return self._loaded_shards[shard_name]

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_name, row = self._index[index]
        shard = self._load_shard(shard_name)
        item = {
            "sample_id": shard["ids"][row],
            "caption": shard["captions"][row],
            "prompt_embeds": _select_index(shard["prompt_embeds"], row),
        }
        if self.dtype is not None and isinstance(item["prompt_embeds"], torch.Tensor):
            item["prompt_embeds"] = item["prompt_embeds"].to(dtype=self.dtype)
        if "negative_prompt_embeds" in shard:
            neg = _select_index(shard["negative_prompt_embeds"], row)
            item["negative_prompt_embeds"] = neg.to(dtype=self.dtype) if self.dtype and isinstance(neg, torch.Tensor) else neg
        return item


def collate_text_cache(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "sample_id": [item["sample_id"] for item in batch],
        "caption": [item["caption"] for item in batch],
    }
    embeds = [item["prompt_embeds"] for item in batch]
    out["prompt_embeds"] = torch.stack(embeds, dim=0) if all(isinstance(x, torch.Tensor) for x in embeds) else embeds
    if "negative_prompt_embeds" in batch[0]:
        neg = [item["negative_prompt_embeds"] for item in batch]
        out["negative_prompt_embeds"] = torch.stack(neg, dim=0) if all(isinstance(x, torch.Tensor) for x in neg) else neg
    return out
