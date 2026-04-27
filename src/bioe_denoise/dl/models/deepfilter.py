"""DeepFilter multipath FCN (Romero et al. 2021).

Reference: *"DeepFilter: An ECG baseline wander removal filter using deep
learning techniques"*, Biomedical Signal Processing & Control.

Architecture: an input "linear inception-like" module that applies parallel
1-D convolutions at multiple dilation/kernel scales, followed by a stack of
convolutional blocks, then a 1×1 projection back to one channel. The original
is published in Keras; this is a faithful PyTorch port with the same block
structure.

Input:  (B, 1, L) — length unconstrained (no strided pooling).
Output: (B, 1, L)
"""

from __future__ import annotations

import torch
from torch import nn


class _MultiKernelBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernels: tuple[int, ...] = (3, 5, 9, 15)):
        super().__init__()
        assert c_out % len(kernels) == 0, "c_out must be divisible by number of branches"
        per = c_out // len(kernels)
        self.branches = nn.ModuleList(
            nn.Conv1d(c_in, per, kernel_size=k, padding=k // 2) for k in kernels
        )
        self.bn = nn.BatchNorm1d(c_out)
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([b(x) for b in self.branches], dim=1)
        return self.act(self.bn(y))


class DeepFilter(nn.Module):
    def __init__(self, base_channels: int = 64, n_blocks: int = 5):
        super().__init__()
        self.input_block = _MultiKernelBlock(1, base_channels)
        self.blocks = nn.ModuleList(
            _MultiKernelBlock(base_channels, base_channels) for _ in range(n_blocks)
        )
        self.output = nn.Conv1d(base_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_block(x)
        for blk in self.blocks:
            z = blk(z) + z  # residual
        return self.output(z)
