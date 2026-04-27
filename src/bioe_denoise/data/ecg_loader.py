"""MIT-BIH Arrhythmia + NSTDB loader.

Downloads the two PhysioNet databases into ``data/raw`` on first use, reads
records with ``wfdb``, and provides helpers to build ``(clean, noisy)`` pairs
at target input SNR using NSTDB noise tracks.

Public functions
----------------
- :func:`download_mitbih_nstdb` — idempotent download
- :func:`load_mitbih_record` — read a single clean record
- :func:`load_nstdb_noises` — load BW / MA / EM noise tracks
- :func:`iter_windows` — segment a long signal into fixed-length windows
- :func:`build_noisy_pair` — mix NSTDB noise into a clean window at a target SNR
- :func:`MITBIH_RECORDS`, :func:`standard_subject_splits` — canonical record IDs
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import wfdb

from bioe_denoise.data.noise import NstdbNoise, add_noise_at_snr

# The 48 standard MIT-BIH Arrhythmia DB records (from PhysioNet mitdb).
MITBIH_RECORDS: tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
)

MITBIH_FS = 360.0  # native sampling rate (Hz)
NSTDB_RECORDS: tuple[str, ...] = ("bw", "ma", "em")


# --- download -----------------------------------------------------------------


def download_mitbih_nstdb(raw_root: str | Path) -> Path:
    """Download MIT-BIH Arrhythmia + NSTDB under ``raw_root`` if not present.

    Returns
    -------
    Path to the directory containing both databases (``raw_root``).
    """
    raw_root = Path(raw_root)
    mitbih_dir = raw_root / "mitdb"
    nstdb_dir = raw_root / "nstdb"
    mitbih_dir.mkdir(parents=True, exist_ok=True)
    nstdb_dir.mkdir(parents=True, exist_ok=True)

    if not _has_record(mitbih_dir, "100"):
        wfdb.dl_database("mitdb", str(mitbih_dir))
    if not _has_record(nstdb_dir, "bw"):
        wfdb.dl_database("nstdb", str(nstdb_dir))
    return raw_root


def _has_record(directory: Path, record: str) -> bool:
    return (directory / f"{record}.hea").exists()


# --- reading ------------------------------------------------------------------


def load_mitbih_record(
    raw_root: str | Path, record: str, channel: int = 0
) -> tuple[np.ndarray, float]:
    """Read one MIT-BIH record.

    Parameters
    ----------
    raw_root : directory containing ``mitdb/``
    record : e.g. ``"100"``
    channel : 0 (MLII) or 1 (V1/V2/V5 depending on record)
    """
    path = Path(raw_root) / "mitdb" / record
    rec = wfdb.rdrecord(str(path))
    sig = rec.p_signal[:, channel].astype(np.float64)
    fs = float(rec.fs)
    if fs != MITBIH_FS:  # all MIT-BIH records are 360 Hz; sanity check
        raise RuntimeError(f"unexpected fs={fs} for record {record}")
    return sig, fs


def load_nstdb_noises(raw_root: str | Path) -> NstdbNoise:
    """Load the three NSTDB noise tracks (BW, MA, EM) at 360 Hz."""
    base = Path(raw_root) / "nstdb"
    tracks: dict[str, np.ndarray] = {}
    fs_seen: float | None = None
    for name in NSTDB_RECORDS:
        rec = wfdb.rdrecord(str(base / name))
        # each NSTDB record is 2-channel; use channel 0 (identical noise in practice)
        tracks[name] = rec.p_signal[:, 0].astype(np.float64)
        if fs_seen is None:
            fs_seen = float(rec.fs)
        elif float(rec.fs) != fs_seen:
            raise RuntimeError("inconsistent NSTDB fs across records")
    assert fs_seen is not None
    return NstdbNoise(bw=tracks["bw"], ma=tracks["ma"], em=tracks["em"], fs=fs_seen)


# --- windowing + mixing -------------------------------------------------------


def iter_windows(
    signal: np.ndarray, window: int, stride: int | None = None
) -> Iterator[np.ndarray]:
    """Yield consecutive fixed-length windows from ``signal``."""
    if stride is None:
        stride = window
    n = signal.size
    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive")
    for start in range(0, n - window + 1, stride):
        yield signal[start : start + window]


def build_noisy_pair(
    clean_window: np.ndarray,
    nstdb: NstdbNoise,
    snr_db_target: float,
    kinds: tuple[str, ...] = ("bw", "ma", "em"),
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Mix one (or several equal-weighted) NSTDB noise kinds into a clean window.

    When multiple kinds are given, their templates are summed first and then
    scaled jointly to hit the target SNR — this matches the standard "mixed
    noise" protocol used in Chiang et al. 2019 and later papers.

    Returns
    -------
    noisy : clean + scaled_noise
    noise_used : the scaled noise actually added
    meta : dict with {'snr_db_target', 'kinds'}
    """
    if len(kinds) == 0:
        raise ValueError("need at least one noise kind")
    rng = rng or np.random.default_rng()

    # Sum selected noise templates, then treat as one template for SNR scaling.
    combined = np.zeros_like(nstdb.sample(kinds[0]), dtype=np.float64)
    for k in kinds:
        combined = combined + nstdb.sample(k)

    noisy, noise_used = add_noise_at_snr(clean_window, combined, snr_db_target, rng)
    meta = {"snr_db_target": snr_db_target, "kinds": tuple(kinds)}
    return noisy, noise_used, meta


# --- canonical splits ---------------------------------------------------------


def standard_subject_splits(seed: int = 0) -> dict[str, list[str]]:
    """Deterministic train/val/test split of MIT-BIH records at the record level.

    There is one record per subject in MIT-BIH, so record-level == subject-level.
    Uses a 70/15/15 split of the 48 records with a fixed seed.
    """
    rng = np.random.default_rng(seed)
    records = list(MITBIH_RECORDS)
    rng.shuffle(records)
    n = len(records)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    train = sorted(records[:n_train])
    val = sorted(records[n_train : n_train + n_val])
    test = sorted(records[n_train + n_val :])
    return {"train": train, "val": val, "test": test}
