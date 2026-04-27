"""Loss functions for denoising training.

- :class:`MSELoss`, :class:`L1Loss`: standard torch passthrough.
- :class:`CompositeMseMad`: MSE plus a maximum-absolute-deviation penalty.
  This is the composite used by DeepFilter (Romero 2021) and shown to reduce
  worst-case point errors on R-peak morphology.
- :class:`SNRLoss`: optimizes SNR directly (negative dB).
"""

from __future__ import annotations

import torch
from torch import nn


class CompositeMseMad(nn.Module):
    """``loss = mse + alpha * mean_batch(max |r - c|)``"""

    def __init__(self, alpha: float = 0.25):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()

    def forward(self, recon: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        diff = (recon - clean).abs()
        # max across time per sample, mean across batch+channel
        mad = diff.flatten(1).max(dim=1).values.mean()
        return self.mse(recon, clean) + self.alpha * mad


class SNRLoss(nn.Module):
    """Negative SNR (dB). Lower (more negative) → better reconstruction."""

    def __init__(self, eps: float = 1e-9):
        super().__init__()
        self.eps = eps

    def forward(self, recon: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        err = recon - clean
        p_sig = (clean * clean).mean(dim=-1)
        p_err = (err * err).mean(dim=-1) + self.eps
        snr = 10.0 * torch.log10(p_sig / p_err + self.eps)
        return -snr.mean()


LOSSES = {
    "mse": nn.MSELoss,
    "l1": nn.L1Loss,
    "composite": CompositeMseMad,
    "snr": SNRLoss,
}


def build_loss(name: str, **kwargs) -> nn.Module:
    if name not in LOSSES:
        raise ValueError(f"unknown loss {name!r}; choices: {sorted(LOSSES)}")
    return LOSSES[name](**kwargs)
