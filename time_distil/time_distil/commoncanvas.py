from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import torch
from datasets import load_dataset
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

DEFAULT_DATASET_ID = "common-canvas/commoncatalog-cc-by"
DEFAULT_SUBDIR = "0/least_dim_range=1024-2048/aspect_ratio_bucket=1-1"


def normalize_commoncanvas_subdirs(subdir: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(subdir, str):
        return [subdir]
    return [str(item) for item in subdir]


def normalize_caption(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").strip()


def is_valid_commoncanvas_row(row: dict[str, Any], *, caption_field: str, image_size: int) -> bool:
    if int(row.get("width", -1)) != int(image_size):
        return False
    if int(row.get("height", -1)) != int(image_size):
        return False
    if row.get("image") is None and row.get("jpg") is None:
        return False
    return bool(normalize_caption(row.get(caption_field)))


def resolve_commoncanvas_shards(
    dataset_id: str = DEFAULT_DATASET_ID,
    subdir: str | list[str] | tuple[str, ...] = DEFAULT_SUBDIR,
    max_shards: int = 2,
) -> list[str]:
    fs = HfFileSystem()
    shard_paths: list[str] = []
    subdirs = normalize_commoncanvas_subdirs(subdir)
    for item in subdirs:
        pattern = f"datasets/{dataset_id}/{item}/*.parquet"
        matches = sorted(fs.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No parquet shards found for {dataset_id!r} under {item!r}")
        shard_paths.extend(matches[: int(max_shards)])
    prefix = f"datasets/{dataset_id}/"
    local_paths: list[str] = []
    for path in shard_paths:
        if not path.startswith(prefix):
            raise ValueError(f"Unexpected shard path format: {path}")
        local_paths.append(
            hf_hub_download(
                repo_id=dataset_id,
                filename=unquote(path[len(prefix) :]),
                repo_type="dataset",
            )
        )
    return local_paths


def build_image_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )


@dataclass
class CommonCanvasDataset(Dataset):
    dataset_id: str = DEFAULT_DATASET_ID
    subdir: str | list[str] | tuple[str, ...] = DEFAULT_SUBDIR
    max_shards: int = 2
    caption_field: str = "blip2_caption"
    image_size: int = 1024
    dataset: Any | None = None

    def __post_init__(self) -> None:
        if self.dataset is None:
            shard_urls = resolve_commoncanvas_shards(
                dataset_id=self.dataset_id,
                subdir=self.subdir,
                max_shards=self.max_shards,
            )
            self.dataset = load_dataset("parquet", data_files={"train": shard_urls}, split="train")
        self._transform = build_image_transform(int(self.image_size))
        self._valid_indices: list[int] = []
        for index in range(len(self.dataset)):
            row = self.dataset[index]
            if is_valid_commoncanvas_row(row, caption_field=self.caption_field, image_size=int(self.image_size)):
                self._valid_indices.append(index)

    def __len__(self) -> int:
        return len(self._valid_indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.dataset[self._valid_indices[index]]
        image = row.get("image")
        if image is None:
            image = Image.open(io.BytesIO(row["jpg"]))
        elif not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        return {
            "sample_id": str(row.get("id", row.get("photoid", self._valid_indices[index]))),
            "caption": normalize_caption(row.get(self.caption_field)),
            "pixel_values": self._transform(image),
            "width": int(row["width"]),
            "height": int(row["height"]),
        }


def collate_commoncanvas(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "caption": [item["caption"] for item in batch],
        "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
        "width": torch.tensor([item["width"] for item in batch], dtype=torch.int64),
        "height": torch.tensor([item["height"] for item in batch], dtype=torch.int64),
    }
