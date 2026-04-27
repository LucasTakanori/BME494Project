"""Reconstruction-quality metrics for denoised signals.

All metrics compare a ``clean`` reference to a ``recon`` estimate. They are
the standard ECG/PPG-denoising quartet:

- ``snr_db`` — output SNR
- ``snr_improvement_db`` — delta SNR (output − input), the headline metric
  for NSTDB-style benchmarks.
- ``rmse`` — root mean square error
- ``prd`` — percentage root-mean-square difference (scale-invariant RMSE)
- ``cosine`` — cosine similarity (waveform-shape agreement)
- ``mad`` — maximum absolute deviation (worst-case point error)

Plus a convenience :func:`all_metrics` that returns the full dict and
:func:`aggregate_by_snr` for per-bucket summaries.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


def _check(clean: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clean = np.asarray(clean, dtype=np.float64)
    other = np.asarray(other, dtype=np.float64)
    if clean.shape != other.shape:
        raise ValueError(f"shape mismatch: {clean.shape} vs {other.shape}")
    if clean.ndim != 1:
        raise ValueError(f"expected 1-D signals, got {clean.ndim}-D")
    return clean, other


def snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR of ``noisy`` relative to ``clean`` reference, in dB."""
    c, n = _check(clean, noisy)
    err = n - c
    p_sig = float(np.mean(c * c))
    p_err = float(np.mean(err * err))
    if p_err <= 0:
        return float("inf")
    return 10.0 * np.log10(p_sig / p_err)


def snr_improvement_db(
    clean: np.ndarray, noisy: np.ndarray, recon: np.ndarray
) -> float:
    """Output SNR minus input SNR, in dB.

    Positive = the method actually helped. This is the primary metric in
    Chiang et al. 2019 and most subsequent ECG-denoising papers.
    """
    return snr_db(clean, recon) - snr_db(clean, noisy)


def rmse(clean: np.ndarray, recon: np.ndarray) -> float:
    c, r = _check(clean, recon)
    return float(np.sqrt(np.mean((r - c) ** 2)))


def prd(clean: np.ndarray, recon: np.ndarray) -> float:
    """Percentage Root-mean-square Difference (``100 * ||r-c|| / ||c||``)."""
    c, r = _check(clean, recon)
    denom = float(np.sqrt(np.sum(c * c)))
    if denom <= 0:
        return float("inf")
    num = float(np.sqrt(np.sum((r - c) ** 2)))
    return 100.0 * num / denom


def cosine(clean: np.ndarray, recon: np.ndarray) -> float:
    c, r = _check(clean, recon)
    denom = float(np.sqrt((c * c).sum() * (r * r).sum()))
    if denom <= 0:
        return 0.0
    return float((c * r).sum() / denom)


def mad(clean: np.ndarray, recon: np.ndarray) -> float:
    """Maximum absolute deviation."""
    c, r = _check(clean, recon)
    return float(np.max(np.abs(r - c)))


# --- bundled metric record ---------------------------------------------------


@dataclass(frozen=True)
class ReconstructionMetrics:
    snr_db_out: float
    snr_improvement_db: float
    rmse: float
    prd: float
    cosine: float
    mad: float


def all_metrics(
    clean: np.ndarray, noisy: np.ndarray, recon: np.ndarray
) -> ReconstructionMetrics:
    return ReconstructionMetrics(
        snr_db_out=snr_db(clean, recon),
        snr_improvement_db=snr_improvement_db(clean, noisy, recon),
        rmse=rmse(clean, recon),
        prd=prd(clean, recon),
        cosine=cosine(clean, recon),
        mad=mad(clean, recon),
    )


def metrics_as_dict(m: ReconstructionMetrics) -> dict[str, float]:
    return asdict(m)


# --- aggregation -------------------------------------------------------------


def aggregate_by_snr(
    input_snrs: list[float],
    metrics: list[ReconstructionMetrics],
    key: str = "snr_improvement_db",
) -> dict[float, float]:
    """Group per-window metrics by input SNR bucket and return the mean.

    Buckets are the unique values in ``input_snrs``. Useful for generating
    the per-SNR curves shown in almost every ECG-denoising paper.
    """
    if len(input_snrs) != len(metrics):
        raise ValueError("input_snrs and metrics must have the same length")
    buckets: dict[float, list[float]] = {}
    for s, m in zip(input_snrs, metrics):
        buckets.setdefault(s, []).append(getattr(m, key))
    return {s: float(np.mean(v)) for s, v in sorted(buckets.items())}
