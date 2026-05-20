from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch.distributed import _functional_collectives as dist_fc
import torch.nn.functional as F


def prompt_embeds_to_model_input(prompt_embeds: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if isinstance(prompt_embeds, torch.Tensor):
        prompt_embeds = prompt_embeds.to(device=device, dtype=dtype)
        return list(prompt_embeds.unbind(dim=0))
    if isinstance(prompt_embeds, list):
        return [item.to(device=device, dtype=dtype) if isinstance(item, torch.Tensor) else item for item in prompt_embeds]
    raise TypeError(f"Unsupported prompt_embeds type: {type(prompt_embeds)!r}")


def transformer_velocity(transformer: Any, latents: torch.Tensor, timesteps: torch.Tensor, prompt_embeds: Any) -> torch.Tensor:
    model_input = list(latents.unsqueeze(2).unbind(dim=0))
    model_t = (1000 - timesteps) / 1000
    pred = transformer(model_input, model_t, prompt_embeds)[0]
    pred = torch.stack([item for item in pred], dim=0)
    if pred.ndim == 5 and pred.shape[2] == 1:
        pred = pred.squeeze(2)
    return pred * -1


@dataclass
class StrategyOutput:
    loss: torch.Tensor
    metrics: dict[str, float]


class DistillationStrategy:
    def compute_loss(self, **kwargs: Any) -> StrategyOutput:
        raise NotImplementedError


def _sample_segment_start(
    timesteps: torch.Tensor,
    teacher_steps_per_target: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> int:
    if timesteps.numel() <= teacher_steps_per_target:
        raise ValueError("Scheduler has too few timesteps for teacher_steps_per_target")
    max_start = timesteps.numel() - teacher_steps_per_target - 1
    return torch.randint(0, max_start + 1, (1,), device=device, generator=generator).item()


def _student_indices(start_index: int, teacher_steps_per_target: int, student_substeps: int) -> list[int]:
    if int(student_substeps) <= 1:
        return [start_index]
    stride = max(1, int(teacher_steps_per_target) // int(student_substeps))
    return [start_index + min(i * stride, int(teacher_steps_per_target) - 1) for i in range(int(student_substeps))]


class SkipStepTeacherStrategy(DistillationStrategy):
    def __init__(self, teacher_steps_per_target: int = 4, student_substeps: int = 1) -> None:
        self.teacher_steps_per_target = int(teacher_steps_per_target)
        self.student_substeps = int(student_substeps)

    def compute_loss(
        self,
        *,
        student: Any,
        teacher: Any,
        scheduler: Any,
        latents: torch.Tensor,
        prompt_embeds: Any,
        generator: torch.Generator | None = None,
    ) -> StrategyOutput:
        device = latents.device
        dtype = latents.dtype
        timesteps = scheduler.timesteps.to(device=device)
        start_index = _sample_segment_start(
            timesteps,
            self.teacher_steps_per_target,
            device=device,
            generator=generator,
        )
        teacher_indices = list(range(start_index, start_index + self.teacher_steps_per_target))
        start_t = timesteps[start_index].expand(latents.shape[0]).to(dtype=dtype)

        teacher_scheduler = copy.deepcopy(scheduler)
        student_scheduler = copy.deepcopy(scheduler)

        with torch.no_grad():
            target = latents
            for idx in teacher_indices:
                t = timesteps[idx].expand(latents.shape[0]).to(dtype=dtype)
                velocity = transformer_velocity(teacher, target, t, prompt_embeds)
                target = teacher_scheduler.step(velocity, timesteps[idx], target, return_dict=True).prev_sample

        student_latents = latents
        student_indices = _student_indices(start_index, self.teacher_steps_per_target, self.student_substeps)
        for idx in student_indices:
            t = timesteps[idx].expand(latents.shape[0]).to(dtype=dtype)
            velocity = transformer_velocity(student, student_latents, t, prompt_embeds)
            student_latents = student_scheduler.step(velocity, timesteps[idx], student_latents, return_dict=True).prev_sample

        loss = F.mse_loss(student_latents.float(), target.float())
        with torch.no_grad():
            update = student_latents - latents
            target_update = target - latents
            metrics = {
                "timestep_start": float(start_t.float().mean().item()),
                "target_norm": float(target.norm().detach().float().item()),
                "student_update_norm": float(update.norm().detach().float().item()),
                "target_update_norm": float(target_update.norm().detach().float().item()),
            }
        return StrategyOutput(loss=loss, metrics=metrics)


def _flatten_features(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


def _gather_across_ranks(x: torch.Tensor) -> torch.Tensor:
    if not dist.is_available() or not dist.is_initialized():
        return x
    world_size = dist.get_world_size()
    if world_size <= 1:
        return x
    if hasattr(dist_fc, "all_gather_tensor"):
        gathered = dist_fc.all_gather_tensor(x, 0, dist.group.WORLD)
        if hasattr(dist_fc, "wait_tensor"):
            gathered = dist_fc.wait_tensor(gathered)
        return gathered
    return torch.cat(list(dist_nn.all_gather(x)), dim=0)


def sliced_wasserstein_distance_squared(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    projections: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if source.shape != target.shape:
        raise ValueError(f"Expected matching shapes for SWD, got {tuple(source.shape)} and {tuple(target.shape)}")
    source = source.float()
    target = target.float()
    feature_dim = source.shape[1]
    directions = torch.randn(
        int(projections),
        feature_dim,
        device=source.device,
        dtype=torch.float32,
        generator=generator,
    )
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
    source_proj = source @ directions.transpose(0, 1)
    target_proj = target @ directions.transpose(0, 1)
    source_sorted, _ = torch.sort(source_proj, dim=0)
    target_sorted, _ = torch.sort(target_proj, dim=0)
    return (source_sorted.float() - target_sorted.float()).pow(2).mean()


def _squared_cdist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    feature_dim = x.shape[1]
    if feature_dim != y.shape[1]:
        raise ValueError(f"Expected matching feature dimensions, got {x.shape[1]} and {y.shape[1]}")
    # Match SWD's per-coordinate scale instead of letting OT cost grow linearly with dimensionality.
    return torch.cdist(x.float(), y.float(), p=2).pow(2) / max(int(feature_dim), 1)


def sinkhorn_transport_cost(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: float,
    iters: int,
) -> torch.Tensor:
    if source.shape[0] == 0 or target.shape[0] == 0:
        raise ValueError("Sinkhorn expects non-empty batches")
    cost = _squared_cdist(source, target)
    n, m = cost.shape
    a = torch.full((n,), 1.0 / n, device=source.device, dtype=torch.float32)
    b = torch.full((m,), 1.0 / m, device=target.device, dtype=torch.float32)
    kernel = torch.exp(-cost / max(float(epsilon), 1e-6)).clamp_min(1e-12)
    u = torch.ones_like(a)
    v = torch.ones_like(b)
    for _ in range(int(iters)):
        u = a / (kernel @ v).clamp_min(1e-12)
        v = b / (kernel.transpose(0, 1) @ u).clamp_min(1e-12)
    transport = u[:, None] * kernel * v[None, :]
    return torch.sum(transport * cost)


def sinkhorn_divergence(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    epsilon: float,
    iters: int,
) -> torch.Tensor:
    st = sinkhorn_transport_cost(source, target, epsilon=epsilon, iters=iters)
    ss = sinkhorn_transport_cost(source, source, epsilon=epsilon, iters=iters)
    tt = sinkhorn_transport_cost(target, target, epsilon=epsilon, iters=iters)
    return st - 0.5 * ss - 0.5 * tt


class FlowMatchTubeSWDStrategy(DistillationStrategy):
    def __init__(
        self,
        teacher_steps_per_target: int = 2,
        student_substeps: int = 1,
        tube_rho: float = 0.0,
        tube_mode: str = "none",
        lambda_pair: float = 1.0,
        lambda_swd: float = 0.0,
        swd_projections: int = 8,
        joint_gamma: float = 1.0,
        distribution_loss: str = "none",
        wasserstein_space: str = "joint",
        sinkhorn_epsilon: float = 0.1,
        sinkhorn_iters: int = 20,
    ) -> None:
        self.teacher_steps_per_target = int(teacher_steps_per_target)
        self.student_substeps = int(student_substeps)
        self.tube_rho = float(tube_rho)
        self.tube_mode = str(tube_mode)
        self.lambda_pair = float(lambda_pair)
        self.lambda_swd = float(lambda_swd)
        self.swd_projections = int(swd_projections)
        self.joint_gamma = float(joint_gamma)
        self.distribution_loss = str(distribution_loss)
        self.wasserstein_space = str(wasserstein_space)
        self.sinkhorn_epsilon = float(sinkhorn_epsilon)
        self.sinkhorn_iters = int(sinkhorn_iters)

    def _tube_width(self, timesteps: torch.Tensor, start_index: int, *, dtype: torch.dtype) -> torch.Tensor:
        if self.tube_mode == "none":
            return timesteps.new_tensor(0.0, dtype=dtype)
        if self.tube_mode != "jump":
            raise ValueError(f"Unsupported tube_mode {self.tube_mode!r}")
        start_s = timesteps[start_index].to(dtype=dtype) / 1000.0
        end_s = timesteps[start_index + self.teacher_steps_per_target].to(dtype=dtype) / 1000.0
        return torch.abs(start_s - end_s) * self.tube_rho

    def compute_loss(
        self,
        *,
        student: Any,
        teacher: Any,
        scheduler: Any,
        x0: torch.Tensor,
        x1: torch.Tensor,
        prompt_embeds: Any,
        generator: torch.Generator | None = None,
    ) -> StrategyOutput:
        if x0.shape != x1.shape:
            raise ValueError(f"Expected x0/x1 to match, got {tuple(x0.shape)} and {tuple(x1.shape)}")
        device = x0.device
        dtype = x0.dtype
        timesteps = scheduler.timesteps.to(device=device)
        start_index = _sample_segment_start(
            timesteps,
            self.teacher_steps_per_target,
            device=device,
            generator=generator,
        )
        teacher_indices = list(range(start_index, start_index + self.teacher_steps_per_target))
        student_indices = _student_indices(start_index, self.teacher_steps_per_target, self.student_substeps)

        start_t = timesteps[start_index].expand(x0.shape[0]).to(dtype=dtype)
        interp_s = (start_t / 1000.0).view(-1, 1, 1, 1)
        xt = (1.0 - interp_s) * x0 + interp_s * x1
        tube_width = self._tube_width(timesteps, start_index, dtype=dtype)
        xt_tilde = xt
        if float(tube_width.item()) > 0:
            xt_tilde = xt + torch.randn_like(xt, generator=generator) * tube_width.view(1, 1, 1, 1)

        teacher_scheduler = copy.deepcopy(scheduler)
        student_scheduler = copy.deepcopy(scheduler)

        with torch.no_grad():
            teacher_latents = xt_tilde
            for idx in teacher_indices:
                t = timesteps[idx].expand(x0.shape[0]).to(dtype=dtype)
                velocity = transformer_velocity(teacher, teacher_latents, t, prompt_embeds)
                teacher_latents = teacher_scheduler.step(
                    velocity, timesteps[idx], teacher_latents, return_dict=True
                ).prev_sample

        student_latents = xt_tilde
        for idx in student_indices:
            t = timesteps[idx].expand(x0.shape[0]).to(dtype=dtype)
            velocity = transformer_velocity(student, student_latents, t, prompt_embeds)
            student_latents = student_scheduler.step(
                velocity, timesteps[idx], student_latents, return_dict=True
            ).prev_sample

        disp_student = student_latents - xt_tilde
        disp_teacher = teacher_latents - xt_tilde
        pair_loss = F.mse_loss(disp_student.float(), disp_teacher.float())
        dist_features_student, dist_features_teacher = self._distribution_features(
            xt_tilde=xt_tilde,
            student_latents=student_latents,
            teacher_latents=teacher_latents,
            disp_student=disp_student,
            disp_teacher=disp_teacher,
        )
        dist_features_student = _gather_across_ranks(dist_features_student)
        dist_features_teacher = _gather_across_ranks(dist_features_teacher)
        transport_loss = torch.zeros((), device=device, dtype=torch.float32)
        if self.lambda_swd > 0 and self.distribution_loss != "none":
            if self.distribution_loss == "swd":
                transport_loss = sliced_wasserstein_distance_squared(
                    dist_features_student,
                    dist_features_teacher,
                    projections=self.swd_projections,
                    generator=generator,
                )
            elif self.distribution_loss == "sinkhorn":
                transport_loss = sinkhorn_divergence(
                    dist_features_student,
                    dist_features_teacher,
                    epsilon=self.sinkhorn_epsilon,
                    iters=self.sinkhorn_iters,
                )
            else:
                raise ValueError(f"Unsupported distribution_loss {self.distribution_loss!r}")
        loss = self.lambda_pair * pair_loss + self.lambda_swd * transport_loss
        with torch.no_grad():
            metrics = {
                "pair_loss": float(pair_loss.detach().item()),
                "distribution_loss": float(transport_loss.detach().item()),
                "tube_width": float(tube_width.detach().item()),
                "timestep_start": float(start_t.float().mean().item()),
                "student_update_norm": float(disp_student.norm().detach().float().item()),
                "target_update_norm": float(disp_teacher.norm().detach().float().item()),
            }
        return StrategyOutput(loss=loss, metrics=metrics)

    def _distribution_features(
        self,
        *,
        xt_tilde: torch.Tensor,
        student_latents: torch.Tensor,
        teacher_latents: torch.Tensor,
        disp_student: torch.Tensor,
        disp_teacher: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.wasserstein_space == "endpoint":
            return _flatten_features(student_latents), _flatten_features(teacher_latents)
        if self.wasserstein_space == "displacement":
            return _flatten_features(disp_student), _flatten_features(disp_teacher)
        if self.wasserstein_space == "joint":
            joint_scale = self.joint_gamma ** 0.5
            return (
                torch.cat([joint_scale * _flatten_features(xt_tilde), _flatten_features(disp_student)], dim=1),
                torch.cat([joint_scale * _flatten_features(xt_tilde), _flatten_features(disp_teacher)], dim=1),
            )
        raise ValueError(f"Unsupported wasserstein_space {self.wasserstein_space!r}")


def build_strategy(config: Any) -> DistillationStrategy:
    name = config.strategy
    if name == "skip_step_teacher":
        return SkipStepTeacherStrategy(
            teacher_steps_per_target=config.teacher_steps_per_target,
            student_substeps=config.student_substeps,
        )
    if name == "fm_tube_swd":
        return FlowMatchTubeSWDStrategy(
            teacher_steps_per_target=config.teacher_steps_per_target,
            student_substeps=config.student_substeps,
            tube_rho=config.tube_rho,
            tube_mode=config.tube_mode,
            lambda_pair=config.lambda_pair,
            lambda_swd=config.lambda_swd,
            swd_projections=config.swd_projections,
            joint_gamma=config.joint_gamma,
            distribution_loss=config.get("distribution_loss", "none"),
            wasserstein_space=config.get("wasserstein_space", "joint"),
            sinkhorn_epsilon=config.get("sinkhorn_epsilon", 0.1),
            sinkhorn_iters=config.get("sinkhorn_iters", 20),
        )
    raise ValueError(f"Unknown distillation strategy {name!r}")
