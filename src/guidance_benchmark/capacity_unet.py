"""Configurable E8 U-Net, independent of the frozen VelocityUNet implementation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class UNetConfig:
    base_channels: int = 64
    multipliers: tuple[int, ...] = (1, 2, 2)
    blocks_per_level: int = 2
    dropout: float = 0.1
    attention_heads: int = 4
    norm_groups: int = 8

    def validate(self) -> None:
        if (
            self.base_channels < 8
            or not self.multipliers
            or self.blocks_per_level < 1
            or self.attention_heads < 1
            or self.norm_groups < 1
            or not 0 <= self.dropout < 1
        ):
            raise ValueError("invalid U-Net dimensions/dropout")
        channels = [self.base_channels * m for m in self.multipliers]
        if any(m < 1 for m in self.multipliers) or any(
            c % self.norm_groups for c in channels
        ):
            raise ValueError(
                "channels must be positive and divisible by normalization groups"
            )
        if channels[-1] % self.attention_heads or self.base_channels % 2:
            raise ValueError("attention heads/time embedding do not divide channels")


class TimeFeatures(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width

    def forward(self, times: torch.Tensor) -> torch.Tensor:
        frequency = torch.exp(
            -math.log(10000)
            * torch.arange(self.width // 2, device=times.device, dtype=times.dtype)
            / (self.width // 2 - 1)
        )
        angle = times[:, None] * frequency[None] * (2 * math.pi)
        return torch.cat((angle.sin(), angle.cos()), dim=1)


class CapacityResBlock(nn.Module):
    def __init__(
        self, incoming: int, outgoing: int, time_width: int, config: UNetConfig
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(config.norm_groups, incoming)
        self.conv1 = nn.Conv2d(incoming, outgoing, 3, padding=1)
        self.time = nn.Linear(time_width, outgoing)
        self.norm2 = nn.GroupNorm(config.norm_groups, outgoing)
        self.dropout = nn.Dropout(config.dropout)
        self.conv2 = nn.Conv2d(outgoing, outgoing, 3, padding=1)
        self.skip = (
            nn.Identity() if incoming == outgoing else nn.Conv2d(incoming, outgoing, 1)
        )

    def forward(self, images: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(images)))
        hidden = hidden + self.time(F.silu(embedding))[:, :, None, None]
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return self.skip(images) + hidden


class SpatialAttention(nn.Module):
    def __init__(self, channels: int, config: UNetConfig) -> None:
        super().__init__()
        self.heads = config.attention_heads
        self.norm = nn.GroupNorm(config.norm_groups, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.projection = nn.Conv1d(channels, channels, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = images.shape
        qkv = self.qkv(self.norm(images).flatten(2)).reshape(
            batch, self.heads, 3 * channels // self.heads, -1
        )
        query, key, value = qkv.chunk(3, dim=2)
        attention = torch.softmax(
            query.transpose(-1, -2) @ key / math.sqrt(channels // self.heads), dim=-1
        )
        hidden = (value @ attention.transpose(-1, -2)).reshape(
            batch, channels, height * width
        )
        return images + self.projection(hidden).reshape(batch, channels, height, width)


class ConditionedBlock(nn.Module):
    def __init__(
        self,
        incoming: int,
        outgoing: int,
        time_width: int,
        config: UNetConfig,
        attention: bool,
    ) -> None:
        super().__init__()
        self.residual = CapacityResBlock(incoming, outgoing, time_width, config)
        self.attention = (
            SpatialAttention(outgoing, config) if attention else nn.Identity()
        )

    def forward(self, images: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        return self.attention(self.residual(images, embedding))


class CapacityUNet(nn.Module):
    """DDPM-style skip stack; attention at the deepest resolution only."""

    def __init__(self, config: UNetConfig = UNetConfig()) -> None:
        super().__init__()
        config.validate()
        self.config = config
        width = config.base_channels
        time_width = width * 4
        self.time = nn.Sequential(
            TimeFeatures(width),
            nn.Linear(width, time_width),
            nn.SiLU(),
            nn.Linear(time_width, time_width),
        )
        self.input = nn.Conv2d(1, width, 3, padding=1)
        channels = [width * multiplier for multiplier in config.multipliers]
        self.encoders = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        skip_channels = [width]
        incoming = width
        for level, outgoing in enumerate(channels):
            blocks = nn.ModuleList()
            for _ in range(config.blocks_per_level):
                blocks.append(
                    ConditionedBlock(
                        incoming,
                        outgoing,
                        time_width,
                        config,
                        level == len(channels) - 1,
                    )
                )
                incoming = outgoing
                skip_channels.append(incoming)
            self.encoders.append(blocks)
            if level < len(channels) - 1:
                self.downsamples.append(
                    nn.Conv2d(incoming, incoming, 3, stride=2, padding=1)
                )
                skip_channels.append(incoming)
        self.middle = nn.ModuleList(
            [
                ConditionedBlock(incoming, incoming, time_width, config, True),
                ConditionedBlock(incoming, incoming, time_width, config, False),
            ]
        )
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(range(len(channels))):
            outgoing = channels[level]
            blocks = nn.ModuleList()
            for _ in range(config.blocks_per_level + 1):
                blocks.append(
                    ConditionedBlock(
                        incoming + skip_channels.pop(),
                        outgoing,
                        time_width,
                        config,
                        level == len(channels) - 1,
                    )
                )
                incoming = outgoing
            self.decoders.append(blocks)
            if level:
                self.upsamples.append(nn.Conv2d(incoming, incoming, 3, padding=1))
        if skip_channels:
            raise ValueError("U-Net skip stack construction mismatch")
        self.norm = nn.GroupNorm(config.norm_groups, incoming)
        self.output = nn.Conv2d(incoming, 1, 3, padding=1)

    def forward(self, images: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        divisor = 2 ** (len(self.config.multipliers) - 1)
        if (
            images.ndim != 4
            or images.shape[1] != 1
            or times.shape != (len(images),)
            or images.shape[2] % divisor
            or images.shape[3] % divisor
        ):
            raise ValueError(
                "expected aligned N,1,H,W inputs and N times; spatial size divisible by U-Net depth"
            )
        embedding = self.time(times)
        hidden = self.input(images)
        skips = [hidden]
        for level, blocks in enumerate(self.encoders):
            for block in blocks:
                hidden = block(hidden, embedding)
                skips.append(hidden)
            if level < len(self.downsamples):
                hidden = self.downsamples[level](hidden)
                skips.append(hidden)
        for block in self.middle:
            hidden = block(hidden, embedding)
        for level, blocks in enumerate(self.decoders):
            for block in blocks:
                hidden = block(torch.cat((hidden, skips.pop()), dim=1), embedding)
            if level < len(self.upsamples):
                hidden = self.upsamples[level](
                    F.interpolate(hidden, scale_factor=2, mode="nearest")
                )
        return self.output(F.silu(self.norm(hidden)))


def parameter_count(config: UNetConfig = UNetConfig()) -> int:
    return sum(
        value.numel()
        for value in CapacityUNet(config).parameters()
        if value.requires_grad
    )
