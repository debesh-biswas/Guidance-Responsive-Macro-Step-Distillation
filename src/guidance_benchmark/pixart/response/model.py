"""Compact fixed-policy latent response network; no changes to earlier models."""

from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class ResponseNet(nn.Module):
    def __init__(self, channels: int = 32, blocks: int = 6) -> None:
        super().__init__()
        if channels < 8 or channels % 8 or blocks < 1:
            raise ValueError("channels divisible by8 and positive blocks required")
        self.body = nn.Sequential(
            nn.Conv2d(8, channels, 3, padding=1),
            nn.SiLU(),
            *(Block(channels) for _ in range(blocks)),
        )
        self.output = nn.Conv2d(channels, 4, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 8:
            raise ValueError("batch by8 by height by width input required")
        return self.output(self.body(x))


def parameter_count() -> int:
    return sum(p.numel() for p in ResponseNet().parameters())
