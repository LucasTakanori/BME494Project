"""1D U-Net for signal denoising.

Classical encoder-decoder with skip connections; 4 down / 4 up stages. The
skip connections help preserve QRS morphology better than a plain FCN.

Input:  (B, 1, L) — L should be divisible by 2**depth (e.g. 1024 for depth 4).
Output: (B, 1, L)
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(c_in: int, c_out: int, kernel: int = 9) -> nn.Sequential:
    pad = kernel // 2
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=kernel, padding=pad),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv1d(c_out, c_out, kernel_size=kernel, padding=pad),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
    )


class UNet1D(nn.Module):
    def __init__(self, base_channels: int = 32, depth: int = 4, kernel: int = 9):
        super().__init__()
        self.depth = depth
        ch = [1] + [base_channels * (2 ** i) for i in range(depth + 1)]

        self.down = nn.ModuleList(
            _conv_block(ch[i], ch[i + 1], kernel=kernel) for i in range(depth)
        )
        self.pool = nn.MaxPool1d(2)
        self.bottleneck = _conv_block(ch[depth], ch[depth + 1], kernel=kernel)

        self.up_conv = nn.ModuleList(
            nn.ConvTranspose1d(ch[depth + 1 - i], ch[depth - i], kernel_size=2, stride=2)
            for i in range(depth)
        )
        self.up_block = nn.ModuleList(
            _conv_block(ch[depth + 1 - i], ch[depth - i], kernel=kernel) for i in range(depth)
        )

        self.out = nn.Conv1d(ch[1], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_len = x.size(-1)
        skips = []
        z = x
        for i in range(self.depth):
            z = self.down[i](z)
            skips.append(z)
            z = self.pool(z)
        z = self.bottleneck(z)
        for i in range(self.depth):
            z = self.up_conv[i](z)
            skip = skips[-1 - i]
            if z.size(-1) != skip.size(-1):
                z = z[..., : skip.size(-1)]
            z = torch.cat([z, skip], dim=1)
            z = self.up_block[i](z)
        z = self.out(z)
        if z.size(-1) != in_len:
            z = z[..., :in_len] if z.size(-1) > in_len else nn.functional.pad(z, (0, in_len - z.size(-1)))
        return z
