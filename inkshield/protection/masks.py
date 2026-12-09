from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


MASK_MODES = ("global", "foreground", "edge", "stroke", "soft_edge")


@dataclass(frozen=True)
class StrokeMasks:
    attack: torch.Tensor
    foreground: torch.Tensor
    edge: torch.Tensor
    stroke: torch.Tensor
    background: torch.Tensor


def _ensure_image(image: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError(f"Expected grayscale image tensor with shape [N,1,H,W], got {tuple(image.shape)}")
    return image


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    kernel = 2 * radius + 1
    return F.max_pool2d(mask, kernel_size=kernel, stride=1, padding=radius)


def _erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    return 1.0 - _dilate(1.0 - mask, radius)


def _sobel_magnitude(image: torch.Tensor) -> torch.Tensor:
    gx = image.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    gy = image.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
    grad_x = F.conv2d(image, gx, padding=1)
    grad_y = F.conv2d(image, gy, padding=1)
    magnitude = (grad_x.square() + grad_y.square()).sqrt()
    scale = magnitude.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    return magnitude / scale


def foreground_mask(image: torch.Tensor, threshold: float = 0.92, dilation: int = 0) -> torch.Tensor:
    """Return a binary mask for dark strokes on a light page background."""
    image = _ensure_image(image)
    mask = (image < threshold).to(image.dtype)
    return _dilate(mask, dilation).clamp(0.0, 1.0)


def edge_mask(
    image: torch.Tensor,
    threshold: float = 0.92,
    edge_threshold: float = 0.12,
    edge_width: int = 1,
) -> torch.Tensor:
    image = _ensure_image(image)
    fg = foreground_mask(image, threshold=threshold, dilation=0)
    boundary = (_dilate(fg, edge_width) - _erode(fg, edge_width)).clamp(0.0, 1.0)
    sobel = (_sobel_magnitude(image) > edge_threshold).to(image.dtype)
    edge = _dilate((boundary + sobel * _dilate(fg, edge_width)).clamp(0.0, 1.0), edge_width)
    return (edge * fg).clamp(0.0, 1.0)


def soft_edge_mask(
    image: torch.Tensor,
    threshold: float = 0.92,
    edge_threshold: float = 0.12,
    edge_width: int = 1,
    soft_width: int = 3,
    background_floor: float = 0.0,
) -> torch.Tensor:
    """Return a soft foreground mask with highest weight near stroke boundaries."""
    fg = foreground_mask(image, threshold=threshold, dilation=0)
    edge = edge_mask(image, threshold=threshold, edge_threshold=edge_threshold, edge_width=edge_width)
    if soft_width > 0:
        kernel = 2 * soft_width + 1
        edge = F.avg_pool2d(_dilate(edge, soft_width), kernel_size=kernel, stride=1, padding=soft_width)
    edge = edge / edge.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    mask = (0.35 * fg + 0.65 * edge).clamp(0.0, 1.0) * fg
    if background_floor > 0:
        mask = torch.maximum(mask, image.new_full((), background_floor))
    return mask


def build_masks(
    image: torch.Tensor,
    mode: str,
    threshold: float = 0.92,
    edge_threshold: float = 0.12,
    edge_width: int = 1,
    soft_width: int = 3,
    foreground_dilation: int = 0,
) -> StrokeMasks:
    if mode not in MASK_MODES:
        raise ValueError(f"Unknown mask mode {mode!r}; expected one of {MASK_MODES}")

    image = _ensure_image(image)
    foreground = foreground_mask(image, threshold=threshold, dilation=foreground_dilation)
    edge = edge_mask(image, threshold=threshold, edge_threshold=edge_threshold, edge_width=edge_width)
    stroke = (foreground - edge).clamp(0.0, 1.0)
    background = (1.0 - foreground).clamp(0.0, 1.0)

    if mode == "global":
        attack = torch.ones_like(image)
    elif mode == "foreground":
        attack = foreground
    elif mode == "edge":
        attack = edge
    elif mode == "stroke":
        attack = stroke
    else:
        attack = soft_edge_mask(
            image,
            threshold=threshold,
            edge_threshold=edge_threshold,
            edge_width=edge_width,
            soft_width=soft_width,
        )

    return StrokeMasks(
        attack=attack.detach(),
        foreground=foreground.detach(),
        edge=edge.detach(),
        stroke=stroke.detach(),
        background=background.detach(),
    )
