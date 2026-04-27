"""Classical FIR/IIR filters for ECG and PPG preprocessing.

All public functions take ``(signal, fs)`` and return a same-length numpy
array. Filters are applied with ``scipy.signal.filtfilt`` for zero-phase
response (important for downstream peak detection — forward-only filtering
shifts R-peaks).

Design choices follow the review literature:
- ECG band: 0.5–40 Hz (Butterworth order 4) — broad enough to preserve QRS
  morphology, narrow enough to reject most BW + EMG.
- PPG band: 0.5–8 Hz (Chebyshev II, order 4) — Liang et al. 2018 "optimal
  filter for short PPG signals" recommends Chebyshev II for its flat passband
  and sharp transition.
- Powerline: 50 or 60 Hz IIR notch, Q=30.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps


def _validate(signal_: np.ndarray, fs: float) -> np.ndarray:
    x = np.asarray(signal_, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected 1-D signal, got shape {x.shape}")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")
    return x


# --- IIR bandpass / high-pass / low-pass --------------------------------------


def butter_bandpass(
    signal_: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass."""
    x = _validate(signal_, fs)
    nyq = 0.5 * fs
    sos = sps.butter(order, [lowcut / nyq, highcut / nyq], btype="bandpass", output="sos")
    return sps.sosfiltfilt(sos, x)


def butter_highpass(
    signal_: np.ndarray, fs: float, cutoff: float, order: int = 4
) -> np.ndarray:
    """High-pass for baseline-wander removal (ECG: 0.5 Hz)."""
    x = _validate(signal_, fs)
    sos = sps.butter(order, cutoff / (0.5 * fs), btype="highpass", output="sos")
    return sps.sosfiltfilt(sos, x)


def butter_lowpass(
    signal_: np.ndarray, fs: float, cutoff: float, order: int = 4
) -> np.ndarray:
    x = _validate(signal_, fs)
    sos = sps.butter(order, cutoff / (0.5 * fs), btype="lowpass", output="sos")
    return sps.sosfiltfilt(sos, x)


def cheby2_bandpass(
    signal_: np.ndarray,
    fs: float,
    lowcut: float = 0.5,
    highcut: float = 8.0,
    order: int = 4,
    rs_db: float = 40.0,
) -> np.ndarray:
    """Chebyshev type II bandpass (flat passband). Default: Liang et al. 2018 PPG."""
    x = _validate(signal_, fs)
    nyq = 0.5 * fs
    sos = sps.cheby2(order, rs_db, [lowcut / nyq, highcut / nyq],
                     btype="bandpass", output="sos")
    return sps.sosfiltfilt(sos, x)


# --- notch -------------------------------------------------------------------


def notch(signal_: np.ndarray, fs: float, f0: float = 50.0, q: float = 30.0) -> np.ndarray:
    """IIR notch at ``f0`` Hz. Default 50 Hz (Europe); use 60 Hz for US."""
    x = _validate(signal_, fs)
    b, a = sps.iirnotch(f0, q, fs=fs)
    return sps.filtfilt(b, a, x)


# --- FIR (Kaiser) -------------------------------------------------------------


def kaiser_bandpass(
    signal_: np.ndarray,
    fs: float,
    lowcut: float,
    highcut: float,
    transition_hz: float = 1.0,
    ripple_db: float = 60.0,
) -> np.ndarray:
    """Linear-phase FIR bandpass via Kaiser window.

    ``transition_hz`` is the transition bandwidth; ``ripple_db`` is the desired
    stopband attenuation. Longer transitions → cheaper filter.
    """
    x = _validate(signal_, fs)
    nyq = 0.5 * fs
    numtaps, beta = sps.kaiserord(ripple_db, transition_hz / nyq)
    if numtaps % 2 == 0:
        numtaps += 1  # odd length for symmetric FIR
    taps = sps.firwin(numtaps, [lowcut, highcut], fs=fs, pass_zero=False,
                      window=("kaiser", beta))
    return sps.filtfilt(taps, 1.0, x)


# --- smoothing ---------------------------------------------------------------


def savgol(signal_: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing. Good lightweight high-frequency suppressor."""
    x = _validate(signal_, fs=1.0)  # fs not used, validate shape only
    if window_length % 2 == 0:
        window_length += 1
    return sps.savgol_filter(x, window_length=window_length, polyorder=polyorder)


def median_baseline(signal_: np.ndarray, fs: float, window_s: float = 0.6) -> np.ndarray:
    """Remove baseline wander by subtracting a sliding median.

    Classical ECG preprocessing (e.g. Kohler, Hennig, Orglmeister 2002).
    Non-linear and immune to QRS distortion — but only effective when the
    window is substantially longer than a QRS complex.
    """
    x = _validate(signal_, fs)
    k = max(3, int(round(window_s * fs)))
    if k % 2 == 0:
        k += 1
    baseline = sps.medfilt(x, kernel_size=k)
    return x - baseline
