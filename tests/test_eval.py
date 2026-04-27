"""Phase 4 smoke tests for evaluation modules."""

from __future__ import annotations

import numpy as np

from bioe_denoise.eval.downstream import (
    estimate_hr_welch, hr_mae_windowed, match_peaks, r_peak_f1,
)
from bioe_denoise.eval.reconstruction import all_metrics


def test_match_peaks_exact():
    ref = np.array([100, 200, 300])
    pred = np.array([100, 200, 300])
    tp, fp, fn = match_peaks(ref, pred, tolerance=5)
    assert (tp, fp, fn) == (3, 0, 0)


def test_match_peaks_tolerance():
    ref = np.array([100, 200, 300])
    pred = np.array([102, 250, 298])  # 102 matches 100, 298 matches 300, 250 is FP
    tp, fp, fn = match_peaks(ref, pred, tolerance=5)
    assert (tp, fp, fn) == (2, 1, 1)


def test_r_peak_f1_on_synthetic_ecg():
    """QRS-like pulses at 1 Hz (60 bpm) over 20 s; F1 should be ~1.0."""
    fs = 360.0
    t = np.arange(int(20 * fs)) / fs
    hr_hz = 1.0
    sig = np.zeros_like(t)
    # approximate QRS as narrow Gaussian
    for beat in np.arange(0.5, 20.0, 1.0 / hr_hz):
        sig += np.exp(-0.5 * ((t - beat) / 0.02) ** 2)
    score = r_peak_f1(sig, sig, fs=fs)
    assert score.f1 > 0.9, f"F1 on synthetic ECG should be high, got {score.f1}"


def test_hr_welch_at_known_frequency():
    fs = 64.0
    t = np.arange(int(60 * fs)) / fs
    # 1.2 Hz = 72 bpm
    sig = np.sin(2 * np.pi * 1.2 * t)
    hr = estimate_hr_welch(sig, fs=fs)
    # Welch bin resolution at nperseg=8*fs is fs/(8*fs) Hz = 0.125 Hz ≈ 7.5 bpm.
    assert abs(hr - 72.0) < 8.0, f"expected ~72 bpm (±1 Welch bin), got {hr}"


def test_hr_mae_windowed_shapes():
    fs = 64.0
    ppg = np.sin(2 * np.pi * 1.2 * np.arange(int(30 * fs)) / fs)
    gt = np.full(15, 72.0)  # per 2-s slot, 30 s / 2 s = 15 slots
    out = hr_mae_windowed(ppg, gt, fs=fs, window_s=8.0, hop_s=2.0)
    assert out["hr_pred"].size > 0
    assert np.isfinite(out["mae"])
    # constant-frequency sinusoid vs constant gt → MAE within one Welch bin (~7.5 bpm)
    assert out["mae"] < 8.0


def test_reconstruction_metrics_identity():
    clean = np.sin(np.linspace(0, 10 * np.pi, 1000))
    noisy = clean + 0.2 * np.random.default_rng(0).standard_normal(1000)
    # recon == clean is the perfect reconstruction
    m = all_metrics(clean, noisy, clean)
    assert m.rmse == 0.0
    assert m.cosine == 1.0
    assert np.isinf(m.snr_db_out)
