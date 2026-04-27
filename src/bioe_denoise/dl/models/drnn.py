"""Deep Recurrent Neural Network denoiser (Antczak 2018).

Reference: *"Deep Recurrent Neural Networks for ECG Signal Denoising"*,
arXiv:1807.11551.

A lightweight bidirectional GRU baseline. Recurrent models are an
architectural contrast to the convolutional FCN / U-Net / DeepFilter family;
they can capture long-range QRS dependencies at a modest parameter count.

Input:  (B, 1, L)
Output: (B, 1, L)
"""

from __future__ import annotations

import torch
from torch import nn


class DRNN(nn.Module):
    def __init__(self, hidden: int = 64, num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=1, hidden_size=hidden, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, L) -> (B, L, 1)
        z = x.transpose(1, 2)
        z, _ = self.rnn(z)
        z = self.head(z)
        return z.transpose(1, 2)
