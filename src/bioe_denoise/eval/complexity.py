"""Model complexity: parameter count, MACs, CPU latency.

Used for the "wearable deployability" dimension of the comparison. A model
that wins on reconstruction RMSE but costs 100× the MACs of an FCN-DAE is
not a practical win on a wrist device.

- :func:`param_count` — trainable parameters.
- :func:`macs` — multiply-accumulate ops for a single forward; uses
  :mod:`ptflops` when installed, otherwise returns ``None``.
- :func:`bench_cpu_latency` — wrapper around
  :func:`bioe_denoise.dl.infer.measure_cpu_latency`.
- :func:`summarise` — one dataclass bundling all three for table output.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
from torch import nn


def param_count(model: nn.Module, trainable_only: bool = True) -> int:
    if trainable_only:
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return int(sum(p.numel() for p in model.parameters()))


def macs(model: nn.Module, length: int) -> int | None:
    """Return MACs for a ``(1, 1, length)`` forward, or ``None`` if ptflops missing."""
    try:
        from ptflops import get_model_complexity_info
    except (ImportError, RuntimeError):
        # ptflops imports torchvision; a torch/torchvision ABI mismatch raises
        # RuntimeError at import time. Fall back to None rather than crashing.
        return None

    model_cpu = model.to("cpu").eval()
    try:
        macs_val, _ = get_model_complexity_info(
            model_cpu, (1, length),
            as_strings=False, print_per_layer_stat=False, verbose=False,
        )
        return int(macs_val)
    except Exception:
        # Some ptflops versions trip on ConvTranspose1d / GRU — fall back silently.
        return None


@dataclass
class ComplexityReport:
    params: int
    macs: int | None
    latency_mean_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    length: int
    batch_size: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarise(
    model: nn.Module,
    length: int,
    batch_size: int = 1,
    iters: int = 20,
) -> ComplexityReport:
    from bioe_denoise.dl.infer import measure_cpu_latency

    p = param_count(model)
    m = macs(model, length)
    lat = measure_cpu_latency(model, length=length, batch_size=batch_size, iters=iters)
    return ComplexityReport(
        params=p, macs=m,
        latency_mean_ms=lat["mean_ms"],
        latency_p50_ms=lat["p50_ms"],
        latency_p95_ms=lat["p95_ms"],
        length=length, batch_size=batch_size,
    )
