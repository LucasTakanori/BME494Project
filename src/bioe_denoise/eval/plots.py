"""Plotting helpers for the comparison report.

Everything writes PNG/PDF to disk; no interactive display. The functions
return the ``matplotlib.figure.Figure`` so callers can further customise
before saving.

Kept deliberately thin — most notebook cells will call these then ``fig.savefig``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


def waveform_overlay(
    clean: np.ndarray, noisy: np.ndarray, cleaned: Mapping[str, np.ndarray],
    fs: float, title: str = "", t_window: tuple[float, float] | None = None,
) -> plt.Figure:
    """Stacked overlay: (clean+noisy) on top, each cleaned method below.

    ``cleaned`` maps method-name → cleaned signal. ``t_window`` zooms in on
    ``(t0, t1)`` seconds — useful for R-peak morphology comparison.
    """
    t = np.arange(clean.size) / fs
    if t_window:
        sl = (t >= t_window[0]) & (t <= t_window[1])
    else:
        sl = slice(None)

    n = 1 + len(cleaned)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.0 * n), sharex=True)
    if n == 1:
        axes = [axes]
    axes[0].plot(t[sl], noisy[sl], color="gray", alpha=0.7, label="noisy")
    axes[0].plot(t[sl], clean[sl], color="black", label="clean")
    axes[0].set_ylabel("noisy/clean")
    axes[0].legend(loc="upper right", fontsize=8)
    for ax, (name, sig) in zip(axes[1:], cleaned.items()):
        ax.plot(t[sl], clean[sl], color="black", alpha=0.5, label="clean")
        ax.plot(t[sl], sig[sl], color="tab:blue", label=name)
        ax.set_ylabel(name)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s)")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def per_snr_curve(
    curves: Mapping[str, Mapping[float, float]],
    ylabel: str = "SNR improvement (dB)",
    title: str = "",
) -> plt.Figure:
    """One line per method over shared input-SNR x-axis."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, bucket in curves.items():
        xs = sorted(bucket.keys())
        ys = [bucket[x] for x in xs]
        ax.plot(xs, ys, marker="o", label=name)
    ax.set_xlabel("input SNR (dB)")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def bland_altman(pred: np.ndarray, ref: np.ndarray, title: str = "") -> plt.Figure:
    """Bland-Altman plot for HR (or any paired scalar)."""
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    mask = np.isfinite(pred) & np.isfinite(ref)
    pred, ref = pred[mask], ref[mask]
    mean = (pred + ref) / 2
    diff = pred - ref
    mu = float(np.mean(diff))
    sd = float(np.std(diff))
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(mean, diff, s=10, alpha=0.5)
    ax.axhline(mu, color="black", label=f"bias = {mu:.2f}")
    ax.axhline(mu + 1.96 * sd, color="red", linestyle="--",
               label=f"+1.96 SD = {mu + 1.96 * sd:.2f}")
    ax.axhline(mu - 1.96 * sd, color="red", linestyle="--",
               label=f"-1.96 SD = {mu - 1.96 * sd:.2f}")
    ax.set_xlabel("mean (pred, ref)")
    ax.set_ylabel("pred − ref")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return fig


def save(fig: plt.Figure, path: str | Path, dpi: int = 140) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
