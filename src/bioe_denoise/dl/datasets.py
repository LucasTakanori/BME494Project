"""torch Datasets for denoising training.

Key design choices:

- **On-the-fly noise mixing.** Clean records live in RAM; each ``__getitem__``
  draws a random window start and a random target SNR, then mixes noise. This
  gives effectively unlimited training samples and makes the model robust to
  a range of SNRs rather than overfitting one operating point.
- **Subject-wise splits only.** The split list (train/val/test) is an argument;
  callers pass the output of ``data.splits.subject_wise_split`` or the
  dataset-specific canonical split. No patient leakage is possible.
- **Deterministic eval mode.** For val/test, pass ``eval_mode=True`` and
  ``length=N`` to get ``N`` fixed (record, start, snr) tuples — results are
  reproducible across runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from bioe_denoise.data import ecg_loader
from bioe_denoise.data.noise import NstdbNoise, add_noise_at_snr


# --- ECG ---------------------------------------------------------------------


@dataclass
class ECGDatasetConfig:
    raw_root: Path
    records: list[str]                       # subjects in this split
    nstdb: NstdbNoise
    window_samples: int = 1024               # ~2.8 s @ 360 Hz
    snr_db_range: tuple[float, float] = (-6.0, 24.0)
    noise_kinds: tuple[str, ...] = ("bw", "ma", "em")
    samples_per_epoch: int = 4096            # training: random sampling, fixed budget
    eval_mode: bool = False                  # if True, deterministic per-idx
    seed: int = 0


class ECGDenoisingDataset(Dataset):
    """MIT-BIH + NSTDB on-the-fly noisy/clean pairs.

    Shapes: ``noisy`` and ``clean`` are ``(1, window_samples)`` float32 tensors.
    Each sample is zero-mean (per-window) to avoid train-time leakage of a DC
    level that downstream networks would latch onto.
    """

    def __init__(self, config: ECGDatasetConfig):
        if not config.records:
            raise ValueError("need at least one record in this split")
        self.cfg = config
        # Pre-load all records into RAM (~30 MB per record × up to 48 → ~1.5 GB max)
        self._records: dict[str, np.ndarray] = {}
        for r in config.records:
            sig, fs = ecg_loader.load_mitbih_record(config.raw_root, r)
            self._records[r] = (sig - sig.mean()).astype(np.float64)
        # For eval_mode, pre-materialise indices so length/content is deterministic.
        self._rng = np.random.default_rng(config.seed)
        if config.eval_mode:
            self._eval_index = self._materialise_eval_index(config.samples_per_epoch)
        else:
            self._eval_index = None

    def _materialise_eval_index(self, n: int) -> list[tuple[str, int, float, tuple[str, ...]]]:
        """Generate a reproducible list of (record, start, snr, kinds) tuples."""
        out: list[tuple[str, int, float, tuple[str, ...]]] = []
        rec_ids = list(self._records)
        snr_grid = np.linspace(self.cfg.snr_db_range[0], self.cfg.snr_db_range[1], 7)
        rng = np.random.default_rng(self.cfg.seed)
        for i in range(n):
            r = rec_ids[i % len(rec_ids)]
            length = self._records[r].size
            start = int(rng.integers(0, length - self.cfg.window_samples))
            snr = float(snr_grid[rng.integers(0, snr_grid.size)])
            out.append((r, start, snr, self.cfg.noise_kinds))
        return out

    def __len__(self) -> int:
        return self.cfg.samples_per_epoch

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self._eval_index is not None:
            r, start, snr_db_target, kinds = self._eval_index[idx]
            rng = np.random.default_rng(self.cfg.seed + idx)
        else:
            # training: fresh randomness per call
            rng = np.random.default_rng()
            r = rng.choice(list(self._records))
            length = self._records[r].size
            start = int(rng.integers(0, length - self.cfg.window_samples))
            snr_db_target = float(rng.uniform(*self.cfg.snr_db_range))
            kinds = self.cfg.noise_kinds

        clean = self._records[r][start : start + self.cfg.window_samples].copy()
        clean = clean - clean.mean()  # per-window zero-mean
        # Build noise template from the chosen kinds (sum, then SNR-scale jointly)
        combined = np.zeros_like(self.cfg.nstdb.bw)
        for k in kinds:
            combined = combined + self.cfg.nstdb.sample(k)
        noisy, _ = add_noise_at_snr(clean, combined, snr_db_target, rng)

        return {
            "clean": torch.from_numpy(clean).float().unsqueeze(0),
            "noisy": torch.from_numpy(noisy).float().unsqueeze(0),
            "snr_db_in": torch.tensor(snr_db_target, dtype=torch.float32),
        }


# --- PPG ---------------------------------------------------------------------


@dataclass
class PPGDatasetConfig:
    clean_signals: list[np.ndarray]          # list of 1-D clean PPGs (e.g. BIDMC)
    accel_signals: list[np.ndarray] | None   # list of (3, T) accel, same length as clean_signals; optional
    window_samples: int = 2048               # ~16 s @ 125 Hz (BIDMC)
    snr_db_range: tuple[float, float] = (-6.0, 12.0)
    samples_per_epoch: int = 4096
    eval_mode: bool = False
    seed: int = 0


class PPGDenoisingDataset(Dataset):
    """Synthetic-motion PPG denoising.

    Ground truth = a clean BIDMC PPG. Noise = a random linear combination of a
    matched-length 3-axis accelerometer segment (drawn from PPG-DaLiA if the
    caller provides ``accel_signals``) convolved with a random short FIR
    kernel — a simple but realistic motion-artifact model.

    When ``accel_signals is None``, Gaussian white noise is used as a fallback
    so training can proceed before PPG-DaLiA is available.
    """

    def __init__(self, config: PPGDatasetConfig):
        if not config.clean_signals:
            raise ValueError("need at least one clean signal")
        self.cfg = config
        self._clean = [np.asarray(s, dtype=np.float64) for s in config.clean_signals]
        if config.accel_signals is not None and len(config.accel_signals) != len(config.clean_signals):
            raise ValueError("accel_signals length must match clean_signals")
        self._accel = (
            [np.asarray(a, dtype=np.float64) for a in config.accel_signals]
            if config.accel_signals is not None
            else None
        )
        self._rng = np.random.default_rng(config.seed)
        if config.eval_mode:
            self._eval_index = self._materialise_eval_index(config.samples_per_epoch)
        else:
            self._eval_index = None

    def _materialise_eval_index(self, n: int) -> list[tuple[int, int, float]]:
        out = []
        rng = np.random.default_rng(self.cfg.seed)
        snr_grid = np.linspace(self.cfg.snr_db_range[0], self.cfg.snr_db_range[1], 5)
        for i in range(n):
            r = i % len(self._clean)
            length = self._clean[r].size
            start = int(rng.integers(0, length - self.cfg.window_samples))
            snr = float(snr_grid[rng.integers(0, snr_grid.size)])
            out.append((r, start, snr))
        return out

    def __len__(self) -> int:
        return self.cfg.samples_per_epoch

    def _motion_noise(self, rng: np.random.Generator, idx: int, start: int) -> np.ndarray:
        n = self.cfg.window_samples
        if self._accel is None:
            return rng.standard_normal(n)
        a = self._accel[idx % len(self._accel)]
        if a.shape[1] < n:
            reps = int(np.ceil(n / a.shape[1])) + 1
            a = np.tile(a, reps)[:, :n + start]
        seg = a[:, start : start + n] if a.shape[1] > n else a[:, :n]
        w = rng.normal(size=3)
        mixed = w @ seg
        k = rng.normal(size=int(rng.integers(3, 12)))
        return np.convolve(mixed, k, mode="same")

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self._eval_index is not None:
            r, start, snr_db_target = self._eval_index[idx]
            rng = np.random.default_rng(self.cfg.seed + idx)
        else:
            rng = np.random.default_rng()
            r = int(rng.integers(0, len(self._clean)))
            length = self._clean[r].size
            start = int(rng.integers(0, length - self.cfg.window_samples))
            snr_db_target = float(rng.uniform(*self.cfg.snr_db_range))

        clean = self._clean[r][start : start + self.cfg.window_samples].copy()
        clean = clean - clean.mean()
        noise_template = self._motion_noise(rng, r, start)
        noisy, _ = add_noise_at_snr(clean, noise_template, snr_db_target, rng)
        return {
            "clean": torch.from_numpy(clean).float().unsqueeze(0),
            "noisy": torch.from_numpy(noisy).float().unsqueeze(0),
            "snr_db_in": torch.tensor(snr_db_target, dtype=torch.float32),
        }
