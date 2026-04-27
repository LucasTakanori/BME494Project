"""Empirical Mode Decomposition denoising.

EMD decomposes a signal into Intrinsic Mode Functions (IMFs) from highest to
lowest frequency. Noise concentrates in the first few IMFs; baseline wander
concentrates in the residue. Denoising then = reconstruct while dropping
noise-dominated IMFs and the residue.

Two IMF-selection strategies:

- ``energy_ratio``: keep IMFs whose energy is at least a fraction of the
  dominant IMF energy (simple and robust).
- ``correlation``: keep IMFs whose Pearson correlation with the input exceeds
  a threshold; aligns with Flandrin et al.'s recommendation for denoising.

EEMD adds noise-assisted averaging to mitigate EMD's mode-mixing issue, at
several-times the compute cost.
"""

from __future__ import annotations

import numpy as np
from PyEMD import EMD, EEMD


def _decompose(
    signal_: np.ndarray, use_eemd: bool, trials: int, max_imf: int | None
) -> np.ndarray:
    x = np.asarray(signal_, dtype=np.float64)
    if use_eemd:
        emd = EEMD(trials=trials)
        imfs = emd(x, max_imf=max_imf if max_imf is not None else -1)
    else:
        emd = EMD()
        imfs = emd(x, max_imf=max_imf if max_imf is not None else -1)
    return np.asarray(imfs, dtype=np.float64)


def emd_denoise(
    signal_: np.ndarray,
    drop_first: int = 1,
    drop_residue: bool = True,
    use_eemd: bool = False,
    trials: int = 50,
    max_imf: int | None = None,
) -> np.ndarray:
    """Reconstruct after dropping the first ``drop_first`` IMFs and residue.

    Simplest and most common EMD denoising recipe: IMF1 dominates high-frequency
    noise; the residue captures baseline wander. Drop both and sum the rest.
    """
    x = np.asarray(signal_, dtype=np.float64)
    imfs = _decompose(x, use_eemd=use_eemd, trials=trials, max_imf=max_imf)
    if imfs.shape[0] == 0:
        return x

    keep = imfs[drop_first:]
    if not drop_residue and imfs.shape[0] > 0:
        residue = x - imfs.sum(axis=0)
        keep = np.vstack([keep, residue[None, :]])

    if keep.shape[0] == 0:
        return np.zeros_like(x)
    return keep.sum(axis=0)


def emd_denoise_by_correlation(
    signal_: np.ndarray,
    corr_threshold: float = 0.1,
    use_eemd: bool = False,
    trials: int = 50,
    max_imf: int | None = None,
) -> np.ndarray:
    """Keep IMFs whose absolute Pearson correlation with the input exceeds ``corr_threshold``.

    Flandrin/Rilling-style selection. Works better than fixed ``drop_first``
    when the noise spreads across multiple IMFs.
    """
    x = np.asarray(signal_, dtype=np.float64)
    imfs = _decompose(x, use_eemd=use_eemd, trials=trials, max_imf=max_imf)
    if imfs.shape[0] == 0:
        return x

    x0 = x - x.mean()
    keep = []
    for imf in imfs:
        y = imf - imf.mean()
        denom = np.sqrt((x0 * x0).sum() * (y * y).sum())
        if denom <= 0:
            continue
        r = float((x0 * y).sum() / denom)
        if abs(r) >= corr_threshold:
            keep.append(imf)

    if not keep:
        return np.zeros_like(x)
    return np.sum(np.asarray(keep), axis=0)
