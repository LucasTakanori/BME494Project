"""Checkpoint loading + batched inference.

A checkpoint saved by :func:`bioe_denoise.dl.train.train_from_config` contains
``model_name``, ``model_kwargs``, and ``state_dict``; :func:`load_checkpoint`
rebuilds the model without the caller needing to know the architecture.

:func:`denoise_signal` accepts a 1-D numpy array of arbitrary length, windows
it with 50% overlap, runs the model on each window, and stitches the outputs
back with a Hann crossfade — so inference length is unconstrained even when
the model was trained on fixed-length windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from bioe_denoise.dl.models import build_model


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def denoise_batch(model: nn.Module, noisy: torch.Tensor) -> torch.Tensor:
    """(B, 1, L) -> (B, 1, L). Assumes model already on correct device."""
    return model(noisy)


@torch.no_grad()
def denoise_signal(
    model: nn.Module,
    signal: np.ndarray,
    window: int,
    hop: int | None = None,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Overlap-add windowed inference on a long 1-D signal.

    ``hop = window // 2`` by default. Hann crossfade across overlapping
    regions removes boundary artifacts from the model.
    """
    if signal.ndim != 1:
        raise ValueError(f"expected 1-D signal, got {signal.shape}")
    hop = hop or window // 2
    n = signal.size
    if n < window:
        # pad to a single window, run, and crop back
        pad = window - n
        s = np.concatenate([signal, np.zeros(pad, dtype=signal.dtype)])
        x = torch.from_numpy(s).float().view(1, 1, -1).to(device)
        y = model(x).squeeze().cpu().numpy()
        return y[:n]

    # Hann window for crossfade; ensure unity partition-of-unity for 50% hop.
    win = np.hanning(window).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    norm = np.zeros(n, dtype=np.float32)
    for start in range(0, n - window + 1, hop):
        seg = signal[start : start + window].astype(np.float32)
        x = torch.from_numpy(seg).view(1, 1, -1).to(device)
        y = model(x).squeeze().cpu().numpy()
        out[start : start + window] += y * win
        norm[start : start + window] += win
    # tail: last segment anchored at n-window
    if (n - window) % hop != 0:
        start = n - window
        seg = signal[start : start + window].astype(np.float32)
        x = torch.from_numpy(seg).view(1, 1, -1).to(device)
        y = model(x).squeeze().cpu().numpy()
        out[start : start + window] += y * win
        norm[start : start + window] += win
    norm[norm < 1e-8] = 1.0
    return out / norm


def measure_cpu_latency(
    model: nn.Module,
    length: int,
    batch_size: int = 1,
    warmup: int = 3,
    iters: int = 20,
) -> dict[str, float]:
    """Mean/p50/p95 CPU latency (ms) for a single forward on ``(batch_size, 1, length)``.

    Forces CPU regardless of model device — wearable-deployability framing.
    """
    import time

    model_cpu = model.to("cpu").eval()
    x = torch.randn(batch_size, 1, length)
    with torch.no_grad():
        for _ in range(warmup):
            model_cpu(x)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model_cpu(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "iters": int(iters),
        "batch_size": int(batch_size),
        "length": int(length),
    }
