"""Differentiable guidance objectives."""

from __future__ import annotations

import torch


def position_loss(images: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Squared distance between smooth image centroids and normalized targets."""
    if images.ndim == 3:
        images = images[:, None]
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("images must have shape (N, 1, H, W) or (N, H, W)")
    if targets.shape != (images.shape[0], 2):
        raise ValueError("targets must have shape (N, 2)")

    height, width = images.shape[-2:]
    weights = images.clamp_min(0)
    mass = weights.sum(dim=(-2, -1)).clamp_min(eps)
    xs = torch.linspace(0, 1, width, device=images.device, dtype=images.dtype)
    ys = torch.linspace(0, 1, height, device=images.device, dtype=images.dtype)
    center_x = (weights * xs.view(1, 1, 1, width)).sum(dim=(-2, -1)) / mass
    center_y = (weights * ys.view(1, 1, height, 1)).sum(dim=(-2, -1)) / mass
    centers = torch.cat((center_x, center_y), dim=1)
    return ((centers - targets) ** 2).sum(dim=1).mean()
