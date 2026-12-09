from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F


ATTACK_METRICS = ("style_distance", "highfreq_distance")


def build_edge_stroke_attack_mask(edge: torch.Tensor, stroke: torch.Tensor, stroke_eps_scale: float) -> torch.Tensor:
    """Use full budget on edges and a reduced budget inside stroke interiors."""
    if stroke_eps_scale < 0:
        raise ValueError("stroke_eps_scale must be non-negative")
    return (edge + stroke_eps_scale * stroke).clamp(0.0, 1.0).detach()


def build_soft_edge_stroke_attack_mask(
    soft_edge: torch.Tensor,
    stroke: torch.Tensor,
    stroke_eps_scale: float,
) -> torch.Tensor:
    """Keep soft-edge weights and add a small stroke-interior budget."""
    if stroke_eps_scale < 0:
        raise ValueError("stroke_eps_scale must be non-negative")
    return (soft_edge + stroke_eps_scale * stroke).clamp(0.0, 1.0).detach()


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    return kernel


def gaussian_blur(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply a small separable Gaussian blur to NCHW tensors."""
    if sigma <= 0:
        return tensor
    kernel_1d = _gaussian_kernel1d(sigma, tensor.device, tensor.dtype)
    radius = kernel_1d.numel() // 2
    channels = tensor.shape[1]
    kernel_x = kernel_1d.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    kernel_y = kernel_1d.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    blurred = F.conv2d(tensor, kernel_x, padding=(0, radius), groups=channels)
    blurred = F.conv2d(blurred, kernel_y, padding=(radius, 0), groups=channels)
    return blurred


def project_masked_linf(clean: torch.Tensor, candidate: torch.Tensor, attack_mask: torch.Tensor, eps: float) -> torch.Tensor:
    max_delta = attack_mask * eps
    delta = torch.minimum(torch.maximum(candidate - clean, -max_delta), max_delta)
    return (clean + delta).clamp(0.0, 1.0).detach()


def apply_post_step_smoothing(
    clean: torch.Tensor,
    candidate: torch.Tensor,
    attack_mask: torch.Tensor,
    eps: float,
    sigma: float,
) -> torch.Tensor:
    """Smooth only the perturbation inside the allowed attack mask."""
    if sigma <= 0:
        return project_masked_linf(clean, candidate, attack_mask, eps)
    delta = candidate - clean
    smoothed_delta = gaussian_blur(delta, sigma)
    masked_delta = smoothed_delta * attack_mask
    return project_masked_linf(clean, clean + masked_delta, attack_mask, eps)


def ssim_tensor(clean: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
    """Differentiable SSIM value averaged over batch and spatial dimensions."""
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(clean, kernel_size=7, stride=1, padding=3)
    mu_y = F.avg_pool2d(adv, kernel_size=7, stride=1, padding=3)
    sigma_x = F.avg_pool2d(clean * clean, kernel_size=7, stride=1, padding=3) - mu_x * mu_x
    sigma_y = F.avg_pool2d(adv * adv, kernel_size=7, stride=1, padding=3) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(clean * adv, kernel_size=7, stride=1, padding=3) - mu_x * mu_y
    value = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    )
    return value.mean()


def ssim_loss(clean: torch.Tensor, adv: torch.Tensor) -> torch.Tensor:
    return (1.0 - ssim_tensor(clean, adv)).clamp_min(0.0)


def _as_float(row: Mapping[str, object], key: str, default: float = math.nan) -> float:
    value = row.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def candidate_satisfies_attack_floor(
    row: Mapping[str, object],
    baseline: Mapping[str, float],
    attack_floor: float,
    metrics: Sequence[str] = ATTACK_METRICS,
) -> bool:
    for metric in metrics:
        base_value = float(baseline.get(metric, math.nan))
        if math.isnan(base_value):
            continue
        if _as_float(row, metric) < attack_floor * base_value:
            return False
    return True


def choose_best_candidate(
    rows: Iterable[Mapping[str, object]],
    baseline: Mapping[str, float],
    attack_floor: float,
    stealth_metric: str = "lpips",
    attack_metrics: Sequence[str] = ATTACK_METRICS,
) -> Mapping[str, object]:
    eligible = [
        row
        for row in rows
        if candidate_satisfies_attack_floor(row, baseline, attack_floor, metrics=attack_metrics)
    ]
    if not eligible:
        eligible = list(rows)
    if not eligible:
        raise ValueError("No candidate rows provided")
    return min(eligible, key=lambda row: _as_float(row, stealth_metric, default=float("inf")))


def read_metrics_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
