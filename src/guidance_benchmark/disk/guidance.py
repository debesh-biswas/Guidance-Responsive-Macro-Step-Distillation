"""Differentiable guidance objectives."""

from __future__ import annotations

import torch


def soft_centroid(images: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Mass-weighted (x, y) centroid in [0, 1] of each image's nonnegative part."""
    if images.ndim == 3:
        images = images[:, None]
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("images must have shape (N, 1, H, W) or (N, H, W)")
    height, width = images.shape[-2:]
    weights = images.clamp_min(0)
    mass = weights.sum(dim=(-2, -1)).clamp_min(eps)
    xs = torch.linspace(0, 1, width, device=images.device, dtype=images.dtype)
    ys = torch.linspace(0, 1, height, device=images.device, dtype=images.dtype)
    center_x = (weights * xs.view(1, 1, 1, width)).sum(dim=(-2, -1)) / mass
    center_y = (weights * ys.view(1, 1, height, 1)).sum(dim=(-2, -1)) / mass
    return torch.cat((center_x, center_y), dim=1)


def position_loss(
    images: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Squared distance between smooth image centroids and normalized targets."""
    if targets.shape != (images.shape[0], 2):
        raise ValueError("targets must have shape (N, 2)")
    return ((soft_centroid(images, eps) - targets) ** 2).sum(dim=1).mean()
