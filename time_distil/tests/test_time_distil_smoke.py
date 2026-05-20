import tempfile
import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from time_distil.commoncanvas_cache import CommonCanvasCacheDataset, collate_commoncanvas_cache, write_commoncanvas_cache
from time_distil.commoncanvas import CommonCanvasDataset, collate_commoncanvas
from time_distil.sampling import run_student_sampling
from time_distil.strategies import FlowMatchTubeSWDStrategy, SkipStepTeacherStrategy, sinkhorn_divergence
from time_distil.text_cache import TextCacheDataset, collate_text_cache, select_caption_records, write_text_cache


class FakePipeline:
    def encode_prompt(self, prompt, **kwargs):
        embeds = []
        for text in prompt:
            value = float(len(text))
            embeds.append(torch.full((4, 3), value))
        return embeds, None


class FakeTransformer(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(float(scale)))

    def forward(self, x, t, cap_feats):
        return ([item * self.scale for item in x],)


class FakeScheduler:
    def __init__(self):
        self.timesteps = torch.arange(10, 0, -1, dtype=torch.float32)

    def step(self, model_output, timestep, sample, return_dict=True):
        return SimpleNamespace(prev_sample=sample - 0.1 * model_output)


class FakeImageProcessor:
    def postprocess(self, image, output_type="pil"):
        value = int(float(image.mean().item()))
        return [Image.new("RGB", (8, 8), color=(value, value, value))]


class FakeVAE:
    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)

    def decode(self, latents, return_dict=False):
        return (latents,)


class FakeSamplingPipeline:
    def __init__(self):
        self.device = torch.device("cpu")
        self.vae = FakeVAE()
        self.image_processor = FakeImageProcessor()
        self.scheduler = SimpleNamespace(sigmas=torch.tensor([0.9, 0.6, 0.3, 0.1, 0.0], dtype=torch.float32))

    def __call__(
        self,
        *,
        prompt,
        negative_prompt,
        height,
        width,
        num_inference_steps,
        guidance_scale,
        generator,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=None,
    ):
        latents = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
        for step_index in range(num_inference_steps):
            latents = latents + 10.0
            if callback_on_step_end is not None:
                callback_kwargs = {"latents": latents.clone()}
                callback_on_step_end(self, step_index, num_inference_steps - step_index, callback_kwargs)
        final_image = self.image_processor.postprocess(latents, output_type="pil")[0]
        return SimpleNamespace(images=[final_image])


class FakeEncodeVAE:
    def __init__(self):
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = SimpleNamespace(scaling_factor=2.0, shift_factor=1.0)

    def encode(self, pixel_values):
        latents = pixel_values[:, :1, :2, :2]
        return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: latents))


class SmokeTests(unittest.TestCase):
    def test_commoncanvas_dataset_filters_and_collates(self):
        rows = [
            {
                "id": "keep-0",
                "width": 1024,
                "height": 1024,
                "blip2_caption": "first caption",
                "image": Image.new("RGB", (1024, 1024), color="red"),
            },
            {
                "id": "drop-size",
                "width": 512,
                "height": 1024,
                "blip2_caption": "wrong size",
                "image": Image.new("RGB", (512, 1024), color="blue"),
            },
            {
                "id": "keep-1",
                "width": 1024,
                "height": 1024,
                "blip2_caption": "second caption",
                "image": Image.new("RGB", (1024, 1024), color="green"),
            },
        ]
        dataset = CommonCanvasDataset(
            caption_field="blip2_caption",
            image_size=1024,
            dataset=rows,
        )
        self.assertEqual(len(dataset), 2)
        batch = collate_commoncanvas([dataset[0], dataset[1]])
        self.assertEqual(batch["pixel_values"].shape, (2, 3, 1024, 1024))
        self.assertEqual(batch["caption"], ["first caption", "second caption"])

    def test_text_cache_dataset_uses_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            metadata = Path(tmp) / "metadata.jsonl"
            metadata.write_text('{"id":"b","caption":"second"}\n{"id":"a","caption":"first"}\n', encoding="utf-8")
            records = select_caption_records(metadata, max_captions=2, seed=123)
            manifest = write_text_cache(
                records,
                FakePipeline(),
                Path(tmp) / "cache",
                model_id="fake/z-image",
                dtype="fp32",
                shard_size=1,
                encode_batch_size=1,
            )
            self.assertEqual(manifest["num_captions"], 2)
            dataset = TextCacheDataset(Path(tmp) / "cache", dtype=torch.float32)
            self.assertEqual(len(dataset), 2)
            batch = collate_text_cache([dataset[0], dataset[1]])
            self.assertEqual(batch["prompt_embeds"].shape, (2, 4, 3))
            self.assertIn("caption", batch)

    def test_commoncanvas_cache_dataset_uses_shards(self):
        rows = [
            {
                "id": "keep-0",
                "width": 8,
                "height": 8,
                "blip2_caption": "alpha",
                "image": Image.new("RGB", (8, 8), color="red"),
            },
            {
                "id": "keep-1",
                "width": 8,
                "height": 8,
                "blip2_caption": "beta",
                "image": Image.new("RGB", (8, 8), color="green"),
            },
        ]
        dataset = CommonCanvasDataset(
            caption_field="blip2_caption",
            image_size=8,
            dataset=rows,
        )
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_commoncanvas_cache(
                dataset=dataset,
                text_pipeline=FakePipeline(),
                vae=FakeEncodeVAE(),
                cache_dir=Path(tmp) / "cache",
                model_id="fake/z-image",
                dtype="fp32",
                shard_size=1,
                encode_batch_size=1,
            )
            self.assertEqual(manifest["num_samples"], 2)
            cached = CommonCanvasCacheDataset(Path(tmp) / "cache", dtype=torch.float32)
            self.assertEqual(len(cached), 2)
            batch = collate_commoncanvas_cache([cached[0], cached[1]])
            self.assertEqual(batch["prompt_embeds"].shape, (2, 4, 3))
            self.assertEqual(batch["latents"].shape, (2, 1, 2, 2))

    def test_commoncanvas_cache_collate_keeps_variable_length_prompt_embeds_as_list(self):
        batch = collate_commoncanvas_cache(
            [
                {
                    "sample_id": "a",
                    "caption": "first",
                    "prompt_embeds": torch.randn(19, 2560),
                    "latents": torch.randn(1, 2, 2),
                },
                {
                    "sample_id": "b",
                    "caption": "second",
                    "prompt_embeds": torch.randn(18, 2560),
                    "latents": torch.randn(1, 2, 2),
                },
            ]
        )
        self.assertIsInstance(batch["prompt_embeds"], list)
        self.assertEqual(len(batch["prompt_embeds"]), 2)
        self.assertEqual(batch["latents"].shape, (2, 1, 2, 2))

    def test_skip_step_teacher_loss_is_finite(self):
        strategy = SkipStepTeacherStrategy(teacher_steps_per_target=2, student_substeps=1)
        latents = torch.randn(2, 3, 4, 4)
        prompt_embeds = [torch.randn(4, 3), torch.randn(4, 3)]
        result = strategy.compute_loss(
            student=FakeTransformer(0.5),
            teacher=FakeTransformer(0.8),
            scheduler=FakeScheduler(),
            latents=latents,
            prompt_embeds=prompt_embeds,
        )
        self.assertTrue(torch.isfinite(result.loss))
        self.assertEqual(set(result.metrics), {"timestep_start", "target_norm", "student_update_norm", "target_update_norm"})

    def test_fm_tube_swd_loss_is_finite_and_reports_metrics(self):
        strategy = FlowMatchTubeSWDStrategy(
            teacher_steps_per_target=2,
            student_substeps=1,
            tube_rho=0.2,
            tube_mode="jump",
            lambda_pair=1.0,
            lambda_swd=0.5,
            swd_projections=4,
            joint_gamma=0.25,
            distribution_loss="swd",
            wasserstein_space="joint",
        )
        generator = torch.Generator().manual_seed(0)
        result = strategy.compute_loss(
            student=FakeTransformer(0.5),
            teacher=FakeTransformer(0.8),
            scheduler=FakeScheduler(),
            x0=torch.randn(2, 3, 4, 4),
            x1=torch.randn(2, 3, 4, 4),
            prompt_embeds=[torch.randn(4, 3), torch.randn(4, 3)],
            generator=generator,
        )
        self.assertTrue(torch.isfinite(result.loss))
        self.assertIn("pair_loss", result.metrics)
        self.assertIn("distribution_loss", result.metrics)
        self.assertIn("tube_width", result.metrics)
        self.assertIn("timestep_start", result.metrics)

    def test_fm_tube_swd_can_reduce_to_pair_loss_only(self):
        strategy = FlowMatchTubeSWDStrategy(
            teacher_steps_per_target=2,
            student_substeps=1,
            tube_rho=0.0,
            tube_mode="none",
            lambda_pair=1.0,
            lambda_swd=0.0,
            swd_projections=4,
            joint_gamma=1.0,
            distribution_loss="none",
        )
        generator = torch.Generator().manual_seed(123)
        result = strategy.compute_loss(
            student=FakeTransformer(0.5),
            teacher=FakeTransformer(0.8),
            scheduler=FakeScheduler(),
            x0=torch.randn(2, 3, 4, 4),
            x1=torch.randn(2, 3, 4, 4),
            prompt_embeds=[torch.randn(4, 3), torch.randn(4, 3)],
            generator=generator,
        )
        self.assertAlmostEqual(float(result.loss.item()), result.metrics["pair_loss"], places=6)
        self.assertEqual(result.metrics["distribution_loss"], 0.0)

    def test_fm_tube_sinkhorn_joint_is_finite(self):
        strategy = FlowMatchTubeSWDStrategy(
            teacher_steps_per_target=2,
            student_substeps=1,
            tube_rho=0.2,
            tube_mode="jump",
            lambda_pair=1.0,
            lambda_swd=0.5,
            joint_gamma=0.25,
            distribution_loss="sinkhorn",
            wasserstein_space="joint",
            sinkhorn_epsilon=0.1,
            sinkhorn_iters=10,
        )
        result = strategy.compute_loss(
            student=FakeTransformer(0.5),
            teacher=FakeTransformer(0.8),
            scheduler=FakeScheduler(),
            x0=torch.randn(2, 3, 4, 4),
            x1=torch.randn(2, 3, 4, 4),
            prompt_embeds=[torch.randn(4, 3), torch.randn(4, 3)],
            generator=torch.Generator().manual_seed(7),
        )
        self.assertTrue(torch.isfinite(result.loss))
        self.assertGreaterEqual(result.metrics["distribution_loss"], 0.0)

    def test_sinkhorn_divergence_is_dimension_normalized(self):
        base_generator = torch.Generator().manual_seed(11)
        low_dim_source = torch.randn(8, 16, generator=base_generator)
        low_dim_target = low_dim_source + 0.1 * torch.randn(8, 16, generator=base_generator)
        high_dim_source = torch.randn(8, 4096, generator=base_generator)
        high_dim_target = high_dim_source + 0.1 * torch.randn(8, 4096, generator=base_generator)

        low_dim_loss = sinkhorn_divergence(low_dim_source, low_dim_target, epsilon=0.1, iters=20)
        high_dim_loss = sinkhorn_divergence(high_dim_source, high_dim_target, epsilon=0.1, iters=20)

        ratio = float(high_dim_loss / low_dim_loss.clamp_min(1e-12))
        self.assertLess(ratio, 5.0)

    def test_student_sampling_gif_uses_internal_steps(self):
        pipeline = FakeSamplingPipeline()
        captured = []

        def fake_export_to_gif(frames, path):
            captured.append((Path(path).name, [frame.getpixel((0, 0))[0] for frame in frames]))

        with tempfile.TemporaryDirectory() as tmp, patch("time_distil.sampling.export_to_gif", side_effect=fake_export_to_gif):
            run_student_sampling(
                pipeline=pipeline,
                output_dir=tmp,
                train_step=7,
                prompts=["test"],
                seeds=[0],
                height=8,
                width=8,
                student_step_counts=[2, 4],
                guidance_scale=1.0,
                make_gif=True,
            )
            metadata = json.loads(
                (Path(tmp) / "student_step_000007_t04_p00_seed0_steps.json").read_text(encoding="utf-8")
            )

        self.assertEqual(
            captured,
            [
                ("student_step_000007_t02_p00_seed0_steps.gif", [10, 20]),
                ("student_step_000007_t04_p00_seed0_steps.gif", [10, 20, 30, 40]),
                ("student_step_000007_p00_seed0_steps.gif", [10, 20, 30, 40]),
            ],
        )
        self.assertEqual(metadata["num_inference_steps"], 4)
        self.assertEqual(metadata["frame_count"], 4)
        self.assertEqual([item["step_number"] for item in metadata["steps"]], [1, 2, 3, 4])
        self.assertEqual([item["timestep"] for item in metadata["steps"]], [4.0, 3.0, 2.0, 1.0])
        for actual, expected in zip([item["sigma"] for item in metadata["steps"]], [0.9, 0.6, 0.3, 0.1]):
            self.assertAlmostEqual(actual, expected, places=6)


if __name__ == "__main__":
    unittest.main()
