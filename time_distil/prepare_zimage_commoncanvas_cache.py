from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from tqdm.auto import tqdm

from time_distil.commoncanvas import CommonCanvasDataset
from time_distil.commoncanvas_cache import (
    load_manifest,
    validate_manifest,
    write_commoncanvas_cache,
)
from time_distil.config import load_config, torch_dtype
from time_distil.models import load_text_encoding_pipeline, load_vae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute CommonCanvas prompt+latent cache for time-distil training.")
    parser.add_argument("--config", required=True, help="Path to time-distil YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    cache_dir = Path(cfg.commoncanvas_cache.cache_dir)
    model_id = cfg.model.pretrained_model_name_or_path
    try:
        manifest = load_manifest(cache_dir)
        validate_manifest(
            manifest,
            model_id=model_id,
            max_sequence_length=cfg.text_cache.max_sequence_length,
            image_size=cfg.data.image_size,
            dataset_id=cfg.data.commoncanvas_dataset,
            subdir=cfg.data.commoncanvas_subdir,
        )
        missing = [shard for shard in manifest["shards"] if not (cache_dir / shard).exists()]
        if not missing:
            logging.info("CommonCanvas cache already exists at %s with %d samples", cache_dir, manifest["num_samples"])
            return
        logging.info("Cache manifest exists but %d shard files are missing; rebuilding %s", len(missing), cache_dir)
    except FileNotFoundError:
        pass
    except ValueError as exc:
        logging.info("CommonCanvas cache at %s does not match config (%s); rebuilding", cache_dir, exc)

    dtype = torch_dtype(cfg.model.dtype)
    dataset = CommonCanvasDataset(
        dataset_id=cfg.data.commoncanvas_dataset,
        subdir=cfg.data.commoncanvas_subdir,
        max_shards=cfg.data.max_shards,
        caption_field=cfg.data.caption_field,
        image_size=cfg.data.image_size,
    )
    text_pipeline = load_text_encoding_pipeline(model_id, dtype=dtype)
    vae = load_vae(model_id, dtype=dtype)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_pipeline.to(device)
    text_pipeline.set_progress_bar_config(disable=True)
    vae.to(device)
    vae.eval()

    class _ProgressTextPipeline:
        def __init__(self, inner, total: int):
            self.inner = inner
            self.progress = tqdm(total=total, desc="Encoding CommonCanvas cache")

        def encode_prompt(self, prompt, **kwargs):
            result = self.inner.encode_prompt(prompt, **kwargs)
            self.progress.update(len(prompt) if isinstance(prompt, list) else 1)
            return result

    wrapper = _ProgressTextPipeline(text_pipeline, len(dataset))
    manifest = write_commoncanvas_cache(
        dataset=dataset,
        text_pipeline=wrapper,
        vae=vae,
        cache_dir=cache_dir,
        model_id=model_id,
        dtype=cfg.model.dtype,
        max_sequence_length=cfg.text_cache.max_sequence_length,
        shard_size=cfg.commoncanvas_cache.shard_size,
        encode_batch_size=cfg.commoncanvas_cache.encode_batch_size,
    )
    wrapper.progress.close()
    logging.info("Wrote CommonCanvas cache manifest with %d shards to %s", len(manifest["shards"]), cache_dir)


if __name__ == "__main__":
    main()
