"""Fully-Convolutional Denoising Autoencoder (Chiang et al. 2019).

Reference: *"Noise Reduction in ECG Signals Using Fully Convolutional Denoising
Autoencoders"* — FCN encoder/decoder with 7/7 conv layers, filter counts
{40,20,20,20,40,1}, kernel 16, strided downsampling by 2 at each encoder stage,
and mirrored transposed-conv decoders.

Input:  (B, 1, L) zero-mean float tensor
Output: (B, 1, L) denoised tensor (same length)
"""

from __future__ import annotations

import torch
from torch import nn


class FCNDenoisingAE(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (40, 20, 20, 20, 40), kernel: int = 16):
        super().__init__()
        channels = tuple(channels)
        pad = kernel // 2

        enc_channels = (1,) + channels
        self.encoder = nn.ModuleList()
        for c_in, c_out in zip(enc_channels[:-1], enc_channels[1:]):
            self.encoder.append(nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=kernel, stride=2, padding=pad),
                nn.ELU(inplace=True),
                nn.BatchNorm1d(c_out),
            ))

        dec_channels = tuple(reversed(channels)) + (1,)
        self.decoder = nn.ModuleList()
        for i, (c_in, c_out) in enumerate(zip(dec_channels[:-1], dec_channels[1:])):
            is_last = (i == len(dec_channels) - 2)
            self.decoder.append(nn.Sequential(
                nn.ConvTranspose1d(c_in, c_out, kernel_size=kernel, stride=2,
                                   padding=pad - 1, output_padding=1),
                nn.Identity() if is_last else nn.ELU(inplace=True),
                nn.Identity() if is_last else nn.BatchNorm1d(c_out),
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_len = x.size(-1)
        z = x
        for block in self.encoder:
            z = block(z)
        for block in self.decoder:
            z = block(z)
        if z.size(-1) != in_len:
            z = z[..., :in_len] if z.size(-1) > in_len else nn.functional.pad(z, (0, in_len - z.size(-1)))
        return z
