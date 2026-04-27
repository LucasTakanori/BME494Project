"""Adaptive filters (LMS / NLMS / RLS).

Primary use here: PPG motion-artifact removal with the accelerometer as the
reference signal. Widrow's LMS is the classic baseline in this literature; the
normalized variant (NLMS) is more robust to reference-signal amplitude changes
and is what most wrist-PPG papers actually deploy.

All functions take:
    d : desired signal        shape (N,)     — the noisy PPG
    x : reference signal      shape (N,)     — a projection of the accel axes
    n_taps : filter length    int            — adaptive FIR order

and return:
    e : estimated clean signal shape (N,)    — d - y_hat
    w : final tap weights      shape (n_taps,)
"""

from __future__ import annotations

import numpy as np


def _prepare(d: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(d, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if d.ndim != 1 or x.ndim != 1:
        raise ValueError("d and x must be 1-D")
    if d.shape != x.shape:
        raise ValueError(f"shape mismatch: d={d.shape} x={x.shape}")
    return d, x


def lms(
    d: np.ndarray,
    x: np.ndarray,
    n_taps: int = 16,
    mu: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Least-Mean-Square adaptive filter.

    e[n] = d[n] - w^T x_window[n]
    w   ← w + mu * e[n] * x_window[n]
    """
    d, x = _prepare(d, x)
    n = d.size
    w = np.zeros(n_taps)
    e = np.zeros(n)
    xpad = np.concatenate([np.zeros(n_taps - 1), x])
    for i in range(n):
        xi = xpad[i : i + n_taps][::-1]  # most-recent sample first
        y = float(w @ xi)
        e[i] = d[i] - y
        w = w + mu * e[i] * xi
    return e, w


def nlms(
    d: np.ndarray,
    x: np.ndarray,
    n_taps: int = 16,
    mu: float = 0.5,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized LMS. ``mu`` is the dimensionless step (0 < mu < 2)."""
    d, x = _prepare(d, x)
    n = d.size
    w = np.zeros(n_taps)
    e = np.zeros(n)
    xpad = np.concatenate([np.zeros(n_taps - 1), x])
    for i in range(n):
        xi = xpad[i : i + n_taps][::-1]
        y = float(w @ xi)
        e[i] = d[i] - y
        norm = float(xi @ xi) + eps
        w = w + (mu / norm) * e[i] * xi
    return e, w


def rls(
    d: np.ndarray,
    x: np.ndarray,
    n_taps: int = 16,
    forget: float = 0.999,
    delta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Recursive Least Squares. Fast-converging but O(n_taps^2) per sample."""
    d, x = _prepare(d, x)
    n = d.size
    w = np.zeros(n_taps)
    P = np.eye(n_taps) / delta
    e = np.zeros(n)
    xpad = np.concatenate([np.zeros(n_taps - 1), x])
    for i in range(n):
        xi = xpad[i : i + n_taps][::-1]
        Pxi = P @ xi
        k = Pxi / (forget + xi @ Pxi)
        y = float(w @ xi)
        e[i] = d[i] - y
        w = w + k * e[i]
        P = (P - np.outer(k, xi) @ P) / forget
    return e, w


# --- helpers -----------------------------------------------------------------


def project_accel(accel_xyz: np.ndarray) -> np.ndarray:
    """Collapse a 3-axis accelerometer signal to a 1-D reference.

    Uses the Euclidean norm of the mean-removed per-axis signals; this works
    better than picking a single axis because motion couples into the PPG
    through whichever axis is dominant at the moment.

    Parameters
    ----------
    accel_xyz : (3, N) array
    """
    a = np.asarray(accel_xyz, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 3:
        raise ValueError(f"accel_xyz must be (3, N), got {a.shape}")
    a = a - a.mean(axis=1, keepdims=True)
    return np.sqrt((a * a).sum(axis=0))
