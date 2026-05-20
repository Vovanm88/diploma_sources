from __future__ import annotations

import argparse
import logging

import torch
from tqdm.auto import tqdm

from time_distil.config import load_config, torch_dtype
from time_distil.models import load_text_encoding_pipeline
from time_distil.text_cache import select_caption_records, write_text_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute Z-Image text-conditioning shards.")
    parser.add_argument("--config", required=True, help="Path to time-distil YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    dtype = torch_dtype(cfg.model.dtype)
    model_id = cfg.model.pretrained_model_name_or_path

    records = select_caption_records(
        cfg.data.metadata_path,
        caption_field=cfg.data.caption_field,
        id_field=cfg.data.id_field,
        max_captions=cfg.data.max_captions,
        seed=cfg.data.seed,
    )
    if not records:
        raise ValueError("No captions selected from metadata file")

    logging.info("Selected %d captions from %s", len(records), cfg.data.metadata_path)
    pipeline = load_text_encoding_pipeline(model_id, dtype=dtype)
    if torch.cuda.is_available():
        pipeline.to("cuda")
    pipeline.set_progress_bar_config(disable=True)

    class _ProgressPipeline:
        def __init__(self, inner):
            self.inner = inner
            self.progress = tqdm(total=len(records), desc="Encoding captions")

        def encode_prompt(self, prompt, **kwargs):
            result = self.inner.encode_prompt(prompt, **kwargs)
            self.progress.update(len(prompt) if isinstance(prompt, list) else 1)
            return result

    wrapper = _ProgressPipeline(pipeline)
    manifest = write_text_cache(
        records=records,
        pipeline=wrapper,
        cache_dir=cfg.text_cache.cache_dir,
        model_id=model_id,
        dtype=cfg.model.dtype,
        max_sequence_length=cfg.text_cache.max_sequence_length,
        shard_size=cfg.text_cache.shard_size,
        encode_batch_size=cfg.text_cache.encode_batch_size,
        caption_field=cfg.data.caption_field,
        max_captions=cfg.data.max_captions,
        seed=cfg.data.seed,
        include_negative=cfg.text_cache.include_negative,
        negative_prompt=cfg.text_cache.negative_prompt,
    )
    wrapper.progress.close()
    logging.info("Wrote text cache manifest with %d shards to %s", len(manifest["shards"]), cfg.text_cache.cache_dir)


if __name__ == "__main__":
    main()
