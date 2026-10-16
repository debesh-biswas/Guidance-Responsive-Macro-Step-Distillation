"""Shared models primitives, moved without numerical changes."""

from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10_000)
            * torch.arange(half, device=times.device, dtype=times.dtype)
            / (half - 1)
        )
        angles = times[:, None] * frequencies[None] * 2 * math.pi
        return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResidualBlock(nn.Module):
    def __init__(
        self, input_channels: int, output_channels: int, time_channels: int
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.time_projection = nn.Linear(time_channels, output_channels)
        self.norm2 = nn.GroupNorm(8, output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def forward(
        self, inputs: torch.Tensor, time_embedding: torch.Tensor
    ) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(inputs)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return hidden + self.skip(inputs)


class VelocityUNet(nn.Module):
    """Compact time-conditioned U-Net for 32×32 single-channel velocity fields."""

    def __init__(self, base_channels: int = 32, input_channels: int = 1) -> None:
        super().__init__()
        if base_channels % 8:
            raise ValueError("base_channels must be divisible by 8")
        time_channels = base_channels * 4
        self.time_embedding = nn.Sequential(
            TimeEmbedding(base_channels),
            nn.Linear(base_channels, time_channels),
            nn.SiLU(),
            nn.Linear(time_channels, time_channels),
        )
        self.input = nn.Conv2d(input_channels, base_channels, 3, padding=1)
        self.encoder = ResidualBlock(base_channels, base_channels, time_channels)
        self.down = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.middle1 = ResidualBlock(
            base_channels * 2, base_channels * 2, time_channels
        )
        self.middle2 = ResidualBlock(
            base_channels * 2, base_channels * 2, time_channels
        )
        self.up = nn.Conv2d(base_channels * 2, base_channels, 3, padding=1)
        self.decoder = ResidualBlock(base_channels * 2, base_channels, time_channels)
        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output = nn.Conv2d(base_channels, 1, 3, padding=1)

    def forward(self, images: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        time_embedding = self.time_embedding(times)
        skip = self.encoder(self.input(images), time_embedding)
        hidden = self.middle1(self.down(skip), time_embedding)
        hidden = self.middle2(hidden, time_embedding)
        hidden = F.interpolate(hidden, scale_factor=2, mode="nearest")
        hidden = self.up(hidden)
        hidden = self.decoder(torch.cat((hidden, skip), dim=1), time_embedding)
        return self.output(F.silu(self.output_norm(hidden)))
