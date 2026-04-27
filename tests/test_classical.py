"""Phase-2 smoke tests for classical filters, wavelet/EMD denoising, and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from bioe_denoise.classical import adaptive, emd, filters, pipelines, wavelet
from bioe_denoise.data import noise
from bioe_denoise.eval import reconstruction as rec


# --- filters -----------------------------------------------------------------


def test_butter_bandpass_preserves_in_band_tone():
    fs = 360.0
    t = np.arange(int(5 * fs)) / fs
    sig = np.sin(2 * np.pi * 10 * t)  # 10 Hz tone, well inside 0.5–40 Hz
    out = filters.butter_bandpass(sig, fs, 0.5, 40.0)
    # amplitude loss < 5%
    assert np.std(out) / np.std(sig) > 0.95


def test_butter_bandpass_suppresses_out_of_band():
    fs = 360.0
    t = np.arange(int(20 * fs)) / fs
    sig = np.sin(2 * np.pi * 150 * t)  # 150 Hz tone, well outside 0.5–40 Hz passband
    out = filters.butter_bandpass(sig, fs, 0.5, 40.0)
    # Exclude filtfilt startup transient (~1 s each end).
    core = slice(int(fs), -int(fs))
    assert np.std(out[core]) / np.std(sig[core]) < 0.05


def test_notch_kills_50hz():
    fs = 360.0
    n = int(5 * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    sig = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    out = filters.notch(sig, fs, f0=50.0)
    # 50 Hz component should be attenuated >20 dB
    def band_power(x, lo, hi):
        f = np.fft.rfftfreq(n, d=1.0 / fs)
        s = np.abs(np.fft.rfft(x)) ** 2
        return s[(f >= lo) & (f <= hi)].sum()
    before = band_power(sig, 48, 52)
    after = band_power(out, 48, 52)
    assert 10 * np.log10(before / max(after, 1e-12)) > 20


def test_median_baseline_removes_dc_drift():
    fs = 360.0
    t = np.arange(int(5 * fs)) / fs
    drift = 0.5 * np.sin(2 * np.pi * 0.2 * t)  # baseline wander ~0.2 Hz
    tone = np.sin(2 * np.pi * 10 * t)
    out = filters.median_baseline(drift + tone, fs, window_s=0.6)
    # dominant low-frequency energy removed
    power_low_before = np.abs(np.fft.rfft(drift + tone))[:5].sum()
    power_low_after = np.abs(np.fft.rfft(out))[:5].sum()
    assert power_low_after < 0.3 * power_low_before


# --- wavelet -----------------------------------------------------------------


def test_swt_denoise_improves_snr_on_gaussian_noise():
    fs = 360.0
    t = np.arange(int(10 * fs)) / fs
    rng = np.random.default_rng(0)
    clean = np.sin(2 * np.pi * 1.2 * t) + 0.3 * np.sin(2 * np.pi * 5 * t)
    noisy, _ = noise.add_noise_at_snr(clean, rng.standard_normal(clean.size), 6.0, rng)
    denoised = wavelet.swt_denoise(noisy, wavelet="db6", level=5, mode="soft")
    assert rec.snr_db(clean, denoised) > rec.snr_db(clean, noisy)


def test_dwt_denoise_preserves_length():
    rng = np.random.default_rng(1)
    sig = rng.standard_normal(1000)
    out = wavelet.dwt_denoise(sig, wavelet="db4", level=4, mode="soft")
    assert out.shape == sig.shape


# --- EMD ---------------------------------------------------------------------


def test_emd_denoise_preserves_length():
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(1024)
    out = emd.emd_denoise(sig, drop_first=1, drop_residue=True)
    assert out.shape == sig.shape


# --- adaptive ----------------------------------------------------------------


def test_nlms_cancels_correlated_noise():
    rng = np.random.default_rng(0)
    n = 20000
    clean = np.sin(2 * np.pi * np.arange(n) * 0.0005)  # very slow tone
    ref = rng.standard_normal(n)                        # "accel-like" reference
    # Desired = clean + *causal* convolution of ref (what the filter can predict).
    kernel = np.array([0.5, 0.3, -0.2])
    noise_cont = np.convolve(ref, kernel, mode="full")[:n]
    contaminated = clean + noise_cont
    e, w = adaptive.nlms(contaminated, ref, n_taps=8, mu=0.1)
    # After convergence the tail residual should approach the clean signal.
    tail = slice(n * 3 // 4, n)
    assert np.std(e[tail] - clean[tail]) < 0.4 * np.std(contaminated[tail] - clean[tail])
    # And the first three taps should approximate the true kernel.
    assert np.allclose(w[:3], kernel, atol=0.05)


def test_project_accel_shape():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 500))
    out = adaptive.project_accel(a)
    assert out.shape == (500,)
    assert np.all(out >= 0)


# --- pipelines ---------------------------------------------------------------


def test_ecg_pipelines_preserve_length():
    fs = 360.0
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(int(5 * fs))
    for name, fn in pipelines.ECG_PIPELINES.items():
        if name == "emd":
            # EMD on random noise is slow and produces odd edge effects; skip in smoke
            continue
        out = fn(sig, fs)
        assert out.shape == sig.shape, f"{name} changed length"


def test_ppg_elgendi_preserves_length():
    fs = 64.0
    rng = np.random.default_rng(0)
    sig = rng.standard_normal(int(30 * fs))
    out = pipelines.ppg_elgendi(sig, fs)
    assert out.shape == sig.shape


# --- metrics -----------------------------------------------------------------


def test_snr_of_identical_signals_is_inf():
    sig = np.sin(np.linspace(0, 10, 1000))
    assert rec.snr_db(sig, sig) == float("inf")


def test_rmse_of_identical_signals_is_zero():
    sig = np.sin(np.linspace(0, 10, 1000))
    assert rec.rmse(sig, sig) == pytest.approx(0.0)


def test_cosine_of_identical_signals_is_one():
    sig = np.sin(np.linspace(0, 10, 1000))
    assert rec.cosine(sig, sig) == pytest.approx(1.0)


def test_snr_improvement_positive_for_real_denoise():
    fs = 360.0
    t = np.arange(int(10 * fs)) / fs
    rng = np.random.default_rng(0)
    clean = np.sin(2 * np.pi * 1.2 * t)
    noisy, _ = noise.add_noise_at_snr(clean, rng.standard_normal(clean.size), 0.0, rng)
    denoised = wavelet.swt_denoise(noisy, "db6", level=5, mode="soft")
    assert rec.snr_improvement_db(clean, noisy, denoised) > 0


def test_aggregate_by_snr_averages_per_bucket():
    ms = [
        rec.ReconstructionMetrics(10, 1, 0.1, 5, 0.99, 0.5),
        rec.ReconstructionMetrics(12, 3, 0.1, 5, 0.99, 0.5),
        rec.ReconstructionMetrics(20, 5, 0.1, 5, 0.99, 0.5),
    ]
    agg = rec.aggregate_by_snr([0, 0, 10], ms, key="snr_improvement_db")
    assert agg[0] == pytest.approx(2.0)
    assert agg[10] == pytest.approx(5.0)
