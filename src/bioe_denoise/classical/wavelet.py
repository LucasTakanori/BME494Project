"""Wavelet-based denoising (DWT and SWT).

Both variants follow the Donoho–Johnstone recipe:
1. Decompose the signal to ``level`` detail coefficients (cD_1, ..., cD_L).
2. Estimate per-level noise sigma from the finest-detail MAD
   (``sigma = median(|cD_1|) / 0.6745``), which is the standard robust
   white-noise estimate.
3. Threshold detail coefficients with either soft or hard thresholding.
4. Reconstruct.

SWT (stationary / undecimated wavelet transform) is shift-invariant and gives
noticeably better ECG denoising than DWT at a modest compute cost; it is the
default in most ECG papers. We expose both.
"""

from __future__ import annotations

import numpy as np
import pywt


_VALID_MODES = ("soft", "hard")


def _mad_sigma(detail: np.ndarray) -> float:
    """Robust noise standard-deviation estimate from a detail band."""
    return float(np.median(np.abs(detail)) / 0.6745)


def _universal_threshold(sigma: float, n: int) -> float:
    return sigma * np.sqrt(2.0 * np.log(max(n, 2)))


def _apply_threshold(c: np.ndarray, thr: float, mode: str) -> np.ndarray:
    return pywt.threshold(c, thr, mode=mode)


def dwt_denoise(
    signal_: np.ndarray,
    wavelet: str = "db6",
    level: int | None = None,
    mode: str = "soft",
    threshold: str = "universal",
) -> np.ndarray:
    """DWT denoising with soft/hard thresholding.

    Parameters
    ----------
    wavelet : pywavelets family name (e.g. ``'db6'``, ``'sym8'``).
    level : decomposition depth; ``None`` → ``pywt.dwt_max_level``.
    mode : ``'soft'`` or ``'hard'``.
    threshold : currently only ``'universal'`` (Donoho–Johnstone).
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}")
    if threshold != "universal":
        raise ValueError("only 'universal' thresholding is currently supported")

    x = np.asarray(signal_, dtype=np.float64)
    if level is None:
        level = pywt.dwt_max_level(x.size, pywt.Wavelet(wavelet).dec_len)

    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level, mode="symmetric")
    # coeffs[0] is approximation (kept); coeffs[1:] are details (thresholded)
    sigma = _mad_sigma(coeffs[-1])  # finest detail → white-noise sigma estimate
    thr = _universal_threshold(sigma, x.size)
    new = [coeffs[0]] + [_apply_threshold(c, thr, mode) for c in coeffs[1:]]
    rec = pywt.waverec(new, wavelet=wavelet, mode="symmetric")
    return rec[: x.size]


def swt_denoise(
    signal_: np.ndarray,
    wavelet: str = "db6",
    level: int | None = None,
    mode: str = "soft",
) -> np.ndarray:
    """Stationary (undecimated) WT denoising. Shift-invariant.

    Handles arbitrary signal lengths by zero-padding to the next multiple of
    ``2**level`` and trimming the output back to the original length.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}")
    x = np.asarray(signal_, dtype=np.float64)
    n = x.size
    if level is None:
        level = pywt.swt_max_level(n)

    # pad to a multiple of 2**level as required by pywt.swt
    pad = (-n) % (1 << level)
    xp = np.pad(x, (0, pad), mode="edge")

    # pywt.swt returns list of (cA, cD) pairs from coarsest to finest
    coeffs = pywt.swt(xp, wavelet=wavelet, level=level, trim_approx=False, norm=False)

    # finest detail = coeffs[-1][1] (last pair, detail element)
    sigma = _mad_sigma(coeffs[-1][1])
    thr = _universal_threshold(sigma, xp.size)

    new_coeffs = []
    for i, (cA, cD) in enumerate(coeffs):
        # threshold details; keep coarsest approximation intact, zero others?
        # Standard SWT denoising keeps all approximations since they are only
        # accessed through the redundant reconstruction — only detail
        # thresholding matters.
        cD_thr = _apply_threshold(cD, thr, mode)
        new_coeffs.append((cA, cD_thr))

    rec = pywt.iswt(new_coeffs, wavelet=wavelet, norm=False)
    return np.asarray(rec, dtype=np.float64)[:n]
