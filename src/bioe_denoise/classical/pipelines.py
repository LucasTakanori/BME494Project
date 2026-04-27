"""End-to-end classical denoising pipelines.

Each pipeline is a named composition of the primitives in ``filters``,
``wavelet``, ``emd``, ``adaptive``. Every pipeline exposes the same callable
signature so they're interchangeable in evaluation code:

    denoised = pipeline(noisy, fs, **kwargs)  # ECG
    denoised = pipeline(noisy, fs, accel=None, **kwargs)  # PPG

The goal is a set of *reasonable* baselines, not a hyperparameter-tuned
champion — the DL side gets the same treatment.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from bioe_denoise.classical import adaptive, emd, filters, wavelet


# --- ECG ----------------------------------------------------------------------


def ecg_bandpass(signal_: np.ndarray, fs: float) -> np.ndarray:
    """Minimal ECG pipeline: bandpass 0.5–40 Hz."""
    return filters.butter_bandpass(signal_, fs, 0.5, 40.0, order=4)


def ecg_bandpass_notch(
    signal_: np.ndarray, fs: float, powerline_hz: float = 50.0
) -> np.ndarray:
    """Bandpass + powerline notch."""
    y = filters.butter_bandpass(signal_, fs, 0.5, 40.0, order=4)
    return filters.notch(y, fs, f0=powerline_hz, q=30.0)


def ecg_wavelet(
    signal_: np.ndarray, fs: float, wavelet_name: str = "db6", level: int = 5
) -> np.ndarray:
    """SWT soft-threshold denoising only (no explicit bandpass)."""
    return wavelet.swt_denoise(signal_, wavelet=wavelet_name, level=level, mode="soft")


def ecg_hybrid(
    signal_: np.ndarray, fs: float, powerline_hz: float = 50.0
) -> np.ndarray:
    """Hybrid: median-baseline removal → notch → SWT soft thresholding.

    This is the "best-known" classical recipe that appears repeatedly in the
    Chatterjee 2020 review: cleanly attacks BW (median), PLI (notch), and
    EMG/MA (wavelet) in sequence.
    """
    y = filters.median_baseline(signal_, fs, window_s=0.6)
    y = filters.notch(y, fs, f0=powerline_hz, q=30.0)
    y = wavelet.swt_denoise(y, wavelet="db6", level=5, mode="soft")
    return y


def ecg_emd(signal_: np.ndarray, fs: float) -> np.ndarray:
    """EMD denoising (drop IMF1 + residue). Slower but captures non-stationary noise."""
    return emd.emd_denoise(signal_, drop_first=1, drop_residue=True)


# --- PPG ----------------------------------------------------------------------


def ppg_elgendi(signal_: np.ndarray, fs: float) -> np.ndarray:
    """Elgendi-style bandpass for PPG: 0.5–8 Hz Chebyshev II (Liang et al. 2018)."""
    return filters.cheby2_bandpass(signal_, fs, lowcut=0.5, highcut=8.0, order=4)


def ppg_wavelet(signal_: np.ndarray, fs: float) -> np.ndarray:
    """Bandpass + SWT soft thresholding."""
    y = filters.cheby2_bandpass(signal_, fs, lowcut=0.5, highcut=8.0, order=4)
    return wavelet.swt_denoise(y, wavelet="sym8", level=5, mode="soft")


def ppg_lms(
    signal_: np.ndarray,
    fs: float,
    accel: np.ndarray,
    accel_fs: float | None = None,
    n_taps: int = 16,
    mu: float = 0.3,
) -> np.ndarray:
    """Bandpass + NLMS adaptive filter with accelerometer reference.

    ``accel`` may be a 1-D already-projected signal or a 3-D (3, T) raw
    accelerometer signal; in the latter case it's collapsed via
    :func:`adaptive.project_accel`. If the accel fs differs from the PPG fs,
    the accel is linearly resampled to match.
    """
    y = filters.cheby2_bandpass(signal_, fs, lowcut=0.5, highcut=8.0, order=4)

    ref = np.asarray(accel, dtype=np.float64)
    if ref.ndim == 2:
        ref = adaptive.project_accel(ref)
    if accel_fs is not None and abs(accel_fs - fs) > 1e-6:
        # linear resample to PPG fs / length match to y
        t_ref = np.arange(ref.size) / accel_fs
        t_target = np.arange(y.size) / fs
        ref = np.interp(t_target, t_ref, ref)
    if ref.size != y.size:
        # final length fix (truncate / pad-with-edge)
        if ref.size > y.size:
            ref = ref[: y.size]
        else:
            ref = np.concatenate([ref, np.full(y.size - ref.size, ref[-1] if ref.size else 0.0)])

    e, _ = adaptive.nlms(y, ref, n_taps=n_taps, mu=mu)
    return e


# --- registries (for eval / CLI) ---------------------------------------------


Denoiser = Callable[..., np.ndarray]


ECG_PIPELINES: dict[str, Denoiser] = {
    "bandpass": ecg_bandpass,
    "bandpass_notch": ecg_bandpass_notch,
    "wavelet": ecg_wavelet,
    "hybrid": ecg_hybrid,
    "emd": ecg_emd,
}


PPG_PIPELINES: dict[str, Denoiser] = {
    "elgendi": ppg_elgendi,
    "wavelet": ppg_wavelet,
    "lms": ppg_lms,  # requires extra accel=... kwarg
}
