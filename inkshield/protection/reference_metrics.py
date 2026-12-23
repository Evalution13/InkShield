from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def psnr(clean: torch.Tensor, adv: torch.Tensor) -> float:
    mse = F.mse_loss(clean, adv).clamp_min(1e-12)
    return float((10.0 * torch.log10(1.0 / mse)).detach().cpu())


def ssim(clean: torch.Tensor, adv: torch.Tensor) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(clean, kernel_size=7, stride=1, padding=3)
    mu_y = F.avg_pool2d(adv, kernel_size=7, stride=1, padding=3)
    sigma_x = F.avg_pool2d(clean * clean, kernel_size=7, stride=1, padding=3) - mu_x * mu_x
    sigma_y = F.avg_pool2d(adv * adv, kernel_size=7, stride=1, padding=3) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(clean * adv, kernel_size=7, stride=1, padding=3) - mu_x * mu_y
    value = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    )
    return float(value.mean().detach().cpu())


def total_variation(tensor: torch.Tensor) -> torch.Tensor:
    dh = (tensor[:, :, 1:, :] - tensor[:, :, :-1, :]).abs().mean()
    dw = (tensor[:, :, :, 1:] - tensor[:, :, :, :-1]).abs().mean()
    return dh + dw


def masked_mean_abs(delta: torch.Tensor, mask: torch.Tensor) -> float:
    denom = mask.sum().clamp_min(1.0)
    return float((delta.abs() * mask).sum().div(denom).detach().cpu())


def masked_energy_ratio(delta: torch.Tensor, mask: torch.Tensor) -> float:
    energy = delta.square()
    total = energy.sum().clamp_min(1e-12)
    return float((energy * mask).sum().div(total).detach().cpu())


def perturbation_stats(clean: torch.Tensor, adv: torch.Tensor, masks) -> Dict[str, float]:
    delta = adv - clean
    return {
        "linf": float(delta.abs().max().detach().cpu()),
        "l2": float(delta.flatten(1).norm(p=2, dim=1).mean().detach().cpu()),
        "psnr": psnr(clean, adv),
        "ssim": ssim(clean, adv),
        "foreground_abs": masked_mean_abs(delta, masks.foreground),
        "background_abs": masked_mean_abs(delta, masks.background),
        "edge_abs": masked_mean_abs(delta, masks.edge),
        "stroke_abs": masked_mean_abs(delta, masks.stroke),
        "foreground_energy_ratio": masked_energy_ratio(delta, masks.foreground),
        "background_energy_ratio": masked_energy_ratio(delta, masks.background),
        "edge_energy_ratio": masked_energy_ratio(delta, masks.edge),
        "stroke_energy_ratio": masked_energy_ratio(delta, masks.stroke),
        "mask_coverage": float(masks.attack.mean().detach().cpu()),
    }


def build_lpips_model(enabled: bool, net: str, device: torch.device):
    if not enabled:
        return None
    try:
        import lpips
    except ImportError as exc:
        raise ImportError("LPIPS requested but package 'lpips' is not installed. Install it or set --lpips_weight 0.") from exc
    model = lpips.LPIPS(net=net).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def lpips_input(image: torch.Tensor, mask: Optional[torch.Tensor] = None, min_size: int = 0) -> torch.Tensor:
    if mask is not None:
        image = image * mask + (1.0 - mask)
    height, width = image.shape[-2:]
    dh, dw = max(0, min_size - height), max(0, min_size - width)
    if dh or dw:
        image = F.pad(image, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2), value=1.0)
    image = image.repeat(1, 3, 1, 1)
    return image.mul(2.0).sub(1.0)


def lpips_loss(clean: torch.Tensor, adv: torch.Tensor, model, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if model is None:
        return clean.new_tensor(0.0)
    if clean.shape != adv.shape:
        raise ValueError(f"LPIPS image sizes differ: {tuple(clean.shape)} vs {tuple(adv.shape)}")
    min_size = 32 if getattr(model, "pnet_type", "alex") == "alex" else 0
    return model(lpips_input(clean, mask, min_size), lpips_input(adv, mask, min_size)).mean()


def lpips_value(clean: torch.Tensor, adv: torch.Tensor, model, mask: Optional[torch.Tensor] = None) -> float:
    if model is None:
        return math.nan
    with torch.no_grad():
        return float(lpips_loss(clean, adv, model, mask).detach().cpu())
