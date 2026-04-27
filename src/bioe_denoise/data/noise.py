"""Noise injection for ECG/PPG denoising benchmarks.

Two entry points:

- ``add_noise_at_snr(clean, noise, snr_db, rng)`` — mix any noise template
  into a clean signal at a target input SNR (dB). Used for NSTDB-based ECG
  benchmarks and for synthetic-motion PPG benchmarks.
- ``powerline(...)``, ``baseline_wander(...)``, ``gaussian(...)`` — generators
  for synthetic noise templates when a real recording isn't available.

The SNR convention is the standard one:

    SNR_dB = 10 * log10( P_signal / P_noise )

where power is mean-squared amplitude. The mixer scales the *noise* (not the
clean signal) to hit the target SNR exactly — this matches the convention used
by NSTDB and by Chiang et al. 2019.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"expected 1-D array, got shape {x.shape}")
    return x


def signal_power(x: np.ndarray) -> float:
    x = _as_1d(x)
    return float(np.mean(x * x))


def snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR of a noisy signal relative to its clean reference, in dB."""
    clean = _as_1d(clean)
    noisy = _as_1d(noisy)
    if clean.shape != noisy.shape:
        raise ValueError("clean and noisy must share shape")
    noise = noisy - clean
    p_sig = signal_power(clean)
    p_noise = signal_power(noise)
    if p_noise <= 0.0:
        return float("inf")
    return 10.0 * np.log10(p_sig / p_noise)


def add_noise_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db_target: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Add a noise template to ``clean`` at a target input SNR.

    ``noise`` may be longer or shorter than ``clean``; if longer, a random
    aligned crop is used; if shorter, it tiles with a random phase offset.

    Returns
    -------
    noisy : ndarray
        ``clean + k * noise_crop`` with ``k`` chosen to hit ``snr_db_target``.
    noise_used : ndarray
        The scaled noise actually added (``noisy - clean``), useful for debug.
    """
    clean = _as_1d(clean)
    noise = _as_1d(noise)
    if rng is None:
        rng = np.random.default_rng()

    n = clean.size
    if noise.size >= n:
        start = int(rng.integers(0, noise.size - n + 1))
        noise_crop = noise[start : start + n]
    else:
        reps = int(np.ceil(n / noise.size)) + 1
        tiled = np.tile(noise, reps)
        start = int(rng.integers(0, noise.size))
        noise_crop = tiled[start : start + n]

    p_sig = signal_power(clean)
    p_noise = signal_power(noise_crop)
    if p_noise <= 0.0:
        raise ValueError("noise template has zero power")

    # scale noise by k so that p_sig / (k^2 * p_noise) == 10^(snr/10)
    k = np.sqrt(p_sig / (p_noise * 10.0 ** (snr_db_target / 10.0)))
    noise_used = k * noise_crop
    return clean + noise_used, noise_used


# --- synthetic noise generators (used as fallbacks / for PLI) -----------------


def gaussian(n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return rng.standard_normal(n)


def powerline(n: int, fs: float, f0: float = 50.0,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Single-tone power-line interference with random phase."""
    rng = rng or np.random.default_rng()
    t = np.arange(n) / fs
    phase = rng.uniform(0, 2 * np.pi)
    return np.sin(2 * np.pi * f0 * t + phase)


def baseline_wander(
    n: int,
    fs: float,
    f_low: float = 0.15,
    f_high: float = 0.5,
    n_components: int = 4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthetic baseline wander as a sum of low-frequency sinusoids.

    Covers the respiratory (0.15–0.3 Hz) and body-movement (~0.5 Hz) range.
    """
    rng = rng or np.random.default_rng()
    t = np.arange(n) / fs
    out = np.zeros(n)
    for _ in range(n_components):
        f = rng.uniform(f_low, f_high)
        phi = rng.uniform(0, 2 * np.pi)
        a = rng.uniform(0.5, 1.0)
        out += a * np.sin(2 * np.pi * f * t + phi)
    return out


def motion_artifact_from_accel(
    accel_xyz: np.ndarray,
    n: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a PPG-style motion artifact template correlated with accelerometer.

    Takes a random linear combination of the 3 accel axes, optionally convolved
    with a short random kernel to model sensor-skin mechanical coupling.

    Parameters
    ----------
    accel_xyz : ndarray (3, T)
    n : target length in samples (cropped/tiled from the mixed accel signal)
    """
    rng = rng or np.random.default_rng()
    accel_xyz = np.asarray(accel_xyz, dtype=np.float64)
    if accel_xyz.ndim != 2 or accel_xyz.shape[0] != 3:
        raise ValueError(f"accel_xyz must have shape (3, T), got {accel_xyz.shape}")

    weights = rng.normal(size=3)
    mixed = weights @ accel_xyz  # (T,)
    # short random FIR kernel, length 5–15
    k_len = int(rng.integers(5, 16))
    kernel = rng.normal(size=k_len)
    mixed = np.convolve(mixed, kernel, mode="same")

    if mixed.size >= n:
        start = int(rng.integers(0, mixed.size - n + 1))
        return mixed[start : start + n]
    reps = int(np.ceil(n / mixed.size)) + 1
    tiled = np.tile(mixed, reps)
    return tiled[:n]


# --- NSTDB noise bank ---------------------------------------------------------


@dataclass(frozen=True)
class NstdbNoise:
    """Container holding the three NSTDB noise tracks at their native fs."""

    bw: np.ndarray  # baseline wander
    ma: np.ndarray  # muscle artifact
    em: np.ndarray  # electrode motion
    fs: float

    def sample(self, kind: str) -> np.ndarray:
        kind = kind.lower()
        if kind == "bw":
            return self.bw
        if kind == "ma":
            return self.ma
        if kind == "em":
            return self.em
        raise ValueError(f"unknown NSTDB noise kind: {kind!r}")
