"""Phase-1 smoke tests — infrastructure, no heavy downloads.

These tests should run in under a second and never hit the network. Download
and end-to-end integration are covered separately by the ``prepare`` CLI.
"""

from __future__ import annotations

import numpy as np
import pytest

from bioe_denoise.data import noise, splits


# --- noise --------------------------------------------------------------------


def test_add_noise_hits_target_snr_exactly():
    rng = np.random.default_rng(0)
    clean = rng.standard_normal(4096)
    template = rng.standard_normal(4096)
    for target in (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0):
        noisy, _ = noise.add_noise_at_snr(clean, template, target, rng)
        actual = noise.snr_db(clean, noisy)
        assert abs(actual - target) < 1e-6, f"{target=} {actual=}"


def test_add_noise_tiles_short_template():
    rng = np.random.default_rng(1)
    clean = rng.standard_normal(10_000)
    short = rng.standard_normal(200)
    noisy, used = noise.add_noise_at_snr(clean, short, 6.0, rng)
    assert noisy.shape == clean.shape
    assert used.shape == clean.shape


def test_add_noise_crops_long_template():
    rng = np.random.default_rng(2)
    clean = rng.standard_normal(1024)
    long = rng.standard_normal(100_000)
    noisy, used = noise.add_noise_at_snr(clean, long, 0.0, rng)
    assert noisy.shape == clean.shape == used.shape


def test_powerline_is_pure_tone():
    fs = 360.0
    n = int(5 * fs)
    sig = noise.powerline(n, fs=fs, f0=50.0, rng=np.random.default_rng(0))
    spec = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    peak_hz = freqs[np.argmax(spec)]
    assert abs(peak_hz - 50.0) < 0.5


def test_baseline_wander_is_low_frequency():
    fs = 360.0
    n = int(10 * fs)
    sig = noise.baseline_wander(n, fs=fs, rng=np.random.default_rng(0))
    power = np.abs(np.fft.rfft(sig)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # tones are generated in 0.15–0.5 Hz; with a 10 s window there is spectral
    # leakage but > 95% of power should sit below 2 Hz (well above the 0.5 Hz
    # upper bound of the generator) and > 90% below 1 Hz.
    total = power.sum()
    assert power[freqs < 2.0].sum() / total > 0.95
    assert power[freqs < 1.0].sum() / total > 0.90


def test_motion_artifact_matches_requested_length():
    rng = np.random.default_rng(3)
    accel = rng.standard_normal((3, 1024))
    out = noise.motion_artifact_from_accel(accel, n=2048, rng=rng)
    assert out.shape == (2048,)


# --- splits -------------------------------------------------------------------


def test_subject_wise_split_is_disjoint():
    ids = [f"S{i}" for i in range(15)]
    sp = splits.subject_wise_split(ids, seed=0)
    splits.assert_disjoint(sp)
    assert sorted(sum(sp.values(), [])) == sorted(ids)


def test_subject_wise_split_is_deterministic():
    ids = [f"S{i}" for i in range(15)]
    a = splits.subject_wise_split(ids, seed=42)
    b = splits.subject_wise_split(ids, seed=42)
    assert a == b


def test_subject_wise_split_respects_ratios_roughly():
    ids = [f"S{i}" for i in range(100)]
    sp = splits.subject_wise_split(ids, ratios=(0.7, 0.15, 0.15), seed=0)
    assert len(sp["train"]) == 70
    assert len(sp["val"]) == 15
    assert len(sp["test"]) == 15


def test_assert_disjoint_catches_leakage():
    bad = {"train": ["A", "B"], "val": ["B"], "test": ["C"]}
    with pytest.raises(ValueError):
        splits.assert_disjoint(bad)


def test_subject_wise_split_rejects_bad_ratios():
    with pytest.raises(ValueError):
        splits.subject_wise_split(["A", "B", "C"], ratios=(0.5, 0.3, 0.3))


# --- canonical per-dataset splits --------------------------------------------


def test_mitbih_standard_splits_are_disjoint():
    from bioe_denoise.data import ecg_loader

    sp = ecg_loader.standard_subject_splits(seed=0)
    splits.assert_disjoint(sp)
    total = sum(sp.values(), [])
    assert sorted(total) == sorted(ecg_loader.MITBIH_RECORDS)


def test_ppg_dalia_standard_splits_are_disjoint():
    from bioe_denoise.data import ppg_loader

    sp = ppg_loader.standard_ppg_dalia_splits(seed=0)
    splits.assert_disjoint(sp)
    total = sum(sp.values(), [])
    assert sorted(total) == sorted(ppg_loader.PPG_DALIA_SUBJECTS)


# --- windowing ---------------------------------------------------------------


def test_iter_windows_non_overlapping():
    from bioe_denoise.data import ecg_loader

    sig = np.arange(100)
    wins = list(ecg_loader.iter_windows(sig, window=10))
    assert len(wins) == 10
    assert np.array_equal(wins[0], np.arange(10))
    assert np.array_equal(wins[-1], np.arange(90, 100))


def test_iter_windows_with_stride():
    from bioe_denoise.data import ecg_loader

    sig = np.arange(20)
    wins = list(ecg_loader.iter_windows(sig, window=10, stride=5))
    assert len(wins) == 3
    assert np.array_equal(wins[1], np.arange(5, 15))
