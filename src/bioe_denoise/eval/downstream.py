"""Downstream-task evaluation.

Reconstruction metrics (SNR, RMSE) answer "how close is the cleaned signal to
the clean reference"; downstream metrics answer "does cleaning actually help
a consumer of the signal". That is the question that matters for wearables.

- **ECG**: R-peak F1 using Pan-Tompkins via :mod:`neurokit2`. Reference peaks
  come from the clean signal; predicted peaks from the candidate signal.
  A tolerance window of 50 ms (~18 samples @ 360 Hz) is the standard in the
  ECG-denoising literature.
- **PPG**: HR MAE (bpm) against a ground-truth HR time series (e.g., the
  ECG-derived ``label_hr`` in PPG-DaLiA). HR is estimated with Welch-based
  peak selection on 8 s windows, 2 s hop — Reiss et al. 2019 convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --- ECG R-peak F1 -----------------------------------------------------------


def _neurokit_peaks(signal: np.ndarray, fs: float) -> np.ndarray:
    """R-peak indices via NeuroKit2 (Pan-Tompkins). Returns empty array on failure."""
    try:
        import neurokit2 as nk
    except ImportError as e:
        raise RuntimeError("neurokit2 not installed; `pip install neurokit2`") from e
    try:
        _, info = nk.ecg_peaks(signal, sampling_rate=int(fs), correct_artifacts=False)
        peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
        return peaks
    except Exception:
        return np.array([], dtype=np.int64)


def match_peaks(
    ref: np.ndarray, pred: np.ndarray, tolerance: int
) -> tuple[int, int, int]:
    """One-to-one nearest-match within ``tolerance`` samples.

    Returns ``(tp, fp, fn)``. Each ref peak can match at most one pred peak.
    """
    ref = np.sort(np.asarray(ref, dtype=np.int64))
    pred = np.sort(np.asarray(pred, dtype=np.int64))
    used = np.zeros(pred.size, dtype=bool)
    tp = 0
    for r in ref:
        if pred.size == 0:
            break
        idx = int(np.argmin(np.abs(pred - r)))
        if not used[idx] and abs(pred[idx] - r) <= tolerance:
            used[idx] = True
            tp += 1
    fp = int((~used).sum())
    fn = int(ref.size - tp)
    return tp, fp, fn


@dataclass(frozen=True)
class RPeakScore:
    precision: float
    recall: float
    f1: float
    n_ref: int
    n_pred: int


def r_peak_f1(
    clean: np.ndarray, candidate: np.ndarray, fs: float, tolerance_ms: float = 50.0
) -> RPeakScore:
    """F1 for R-peaks on ``candidate`` vs Pan-Tompkins(reference=``clean``)."""
    tol = int(round(tolerance_ms * 1e-3 * fs))
    ref = _neurokit_peaks(clean, fs)
    pred = _neurokit_peaks(candidate, fs)
    tp, fp, fn = match_peaks(ref, pred, tolerance=tol)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return RPeakScore(precision=precision, recall=recall, f1=f1,
                      n_ref=int(ref.size), n_pred=int(pred.size))


# --- PPG HR MAE --------------------------------------------------------------


def estimate_hr_welch(
    ppg: np.ndarray, fs: float, band: tuple[float, float] = (0.6, 3.5)
) -> float:
    """HR estimate (bpm) from the dominant spectral peak of ``ppg`` in ``band``.

    A simple Welch-based estimator following Reiss et al. 2019; chosen over
    peak-counting because it tolerates residual motion artifacts.
    """
    from scipy.signal import welch

    nperseg = min(len(ppg), int(8 * fs))
    f, pxx = welch(ppg, fs=fs, nperseg=nperseg)
    mask = (f >= band[0]) & (f <= band[1])
    if not mask.any():
        return float("nan")
    f_band = f[mask]
    p_band = pxx[mask]
    return float(f_band[int(np.argmax(p_band))] * 60.0)


def hr_mae_windowed(
    ppg: np.ndarray,
    gt_hr: np.ndarray,
    fs: float,
    window_s: float = 8.0,
    hop_s: float = 2.0,
) -> dict[str, float]:
    """HR MAE (bpm) between windowed Welch HR and a per-2s ground truth.

    ``gt_hr`` is a 1-D series aligned per ``hop_s``. The returned dict has
    ``mae``, ``rmse``, and the per-window arrays under ``hr_pred`` / ``hr_ref``.
    """
    w = int(round(window_s * fs))
    h = int(round(hop_s * fs))
    preds: list[float] = []
    refs: list[float] = []
    n_gt = gt_hr.size
    for i, start in enumerate(range(0, ppg.size - w + 1, h)):
        if i >= n_gt:
            break
        seg = ppg[start : start + w]
        preds.append(estimate_hr_welch(seg, fs))
        refs.append(float(gt_hr[i]))
    if not preds:
        return {"mae": float("nan"), "rmse": float("nan"),
                "hr_pred": np.array([]), "hr_ref": np.array([])}
    pred = np.asarray(preds)
    ref = np.asarray(refs)
    err = pred - ref
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "hr_pred": pred,
        "hr_ref": ref,
    }
