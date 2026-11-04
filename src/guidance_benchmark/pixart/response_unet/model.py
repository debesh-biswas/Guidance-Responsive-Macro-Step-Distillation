"""Layout-aware response U-Net with a whole-latent receptive field.

Down: stride-2 conv. Up: conv + PixelShuffle. Both have deterministic CUDA
backward passes (nearest/bilinear upsampling backward does not).
"""

from __future__ import annotations
import torch
from torch import nn

IN_CHANNELS = 10  # s674(4) δ674(4) box(1) attention(1)


class Res(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, cin), nn.SiLU(), nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(8, cout), nn.SiLU(), nn.Conv2d(cout, cout, 3, padding=1),
        )
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.layers(x)


class LayoutUNet(nn.Module):
    def __init__(self, width: int = 64) -> None:
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError("width must be a positive multiple of 8")
        w = [width, 2 * width, 4 * width, 4 * width]
        self.stem = nn.Conv2d(IN_CHANNELS, w[0], 3, padding=1)
        self.enc = nn.ModuleList(Res(w[i], w[i]) for i in range(4))
        self.down = nn.ModuleList(nn.Conv2d(w[i], w[i + 1], 3, stride=2, padding=1) for i in range(3))
        self.mid = nn.Sequential(Res(w[3], w[3]), Res(w[3], w[3]))
        self.up = nn.ModuleList(
            nn.Sequential(nn.Conv2d(w[i + 1], 4 * w[i], 3, padding=1), nn.PixelShuffle(2)) for i in range(3)
        )
        self.dec = nn.ModuleList(Res(2 * w[i], w[i]) for i in range(3))
        self.out = nn.Sequential(nn.GroupNorm(8, w[0]), nn.SiLU(), nn.Conv2d(w[0], 4, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != IN_CHANNELS or x.shape[-1] % 8 or x.shape[-2] % 8:
            raise ValueError("batch × 10 × H × W input with H, W divisible by 8 required")
        h = self.stem(x)
        skips = []
        for i in range(3):
            h = self.enc[i](h)
            skips.append(h)
            h = self.down[i](h)
        h = self.mid(self.enc[3](h))
        for i in reversed(range(3)):
            h = self.dec[i](torch.cat([self.up[i](h), skips[i]], dim=1))
        return self.out(h)


def parameter_count(width: int = 64) -> int:
    return sum(p.numel() for p in LayoutUNet(width).parameters())
