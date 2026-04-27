"""PPG dataset loaders: BIDMC, BUT PPG, PPG-DaLiA.

- **BIDMC** (PhysioNet ``bidmc``): 53 × 8-minute ICU recordings, 125 Hz PPG+ECG,
  generally clean — used as clean reference for synthetic-noise benchmarks.
- **BUT PPG** (PhysioNet ``butppg``): 3888 × 10-second finger PPG recordings
  with quality labels — used for SQI calibration and real-world testing.
- **PPG-DaLiA** (UCI dataset 495): 15 subjects, wrist PPG @ 64 Hz + tri-axial
  accelerometer + chest ECG during 8 daily activities — the realistic
  motion-artifact benchmark; also provides accelerometer for LMS adaptive
  filtering.

PPG-DaLiA is distributed as a ZIP from UCI and is not on PhysioNet, so it
cannot be fetched with ``wfdb``; see :func:`download_ppg_dalia` for the manual
path.
"""

from __future__ import annotations

import pickle
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import wfdb


BIDMC_FS = 125.0
PPG_DALIA_FS = 64.0  # wrist BVP channel native fs
PPG_DALIA_ACC_FS = 32.0  # wrist accelerometer native fs

PPG_DALIA_URL = (
    "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
)


# --- BIDMC --------------------------------------------------------------------


def download_bidmc(raw_root: str | Path) -> Path:
    root = Path(raw_root) / "bidmc"
    root.mkdir(parents=True, exist_ok=True)
    if not any(root.glob("bidmc_*.hea")):
        wfdb.dl_database("bidmc", str(root))
    return root


def list_bidmc_records(raw_root: str | Path) -> list[str]:
    root = Path(raw_root) / "bidmc"
    recs = sorted(p.stem for p in root.glob("bidmc_*.hea"))
    return recs


def load_bidmc_record(
    raw_root: str | Path, record: str
) -> dict[str, np.ndarray | float]:
    """Read one BIDMC record. Returns {'ppg', 'ecg', 'fs'} (channels optional)."""
    rec = wfdb.rdrecord(str(Path(raw_root) / "bidmc" / record))
    signals = {name.upper(): rec.p_signal[:, i] for i, name in enumerate(rec.sig_name)}
    out: dict[str, np.ndarray | float] = {"fs": float(rec.fs)}
    # BIDMC uses 'PLETH' for PPG and 'II'/'V'/etc for ECG
    if "PLETH" in signals:
        out["ppg"] = signals["PLETH"].astype(np.float64)
    for ecg_key in ("II", "V", "AVR", "I"):
        if ecg_key in signals:
            out["ecg"] = signals[ecg_key].astype(np.float64)
            break
    return out


# --- BUT PPG ------------------------------------------------------------------


def download_but_ppg(raw_root: str | Path) -> Path:
    root = Path(raw_root) / "butppg"
    root.mkdir(parents=True, exist_ok=True)
    # BUT PPG is hosted at PhysioNet as 'but-ppg'
    if not any(root.glob("*.hea")):
        wfdb.dl_database("but-ppg", str(root))
    return root


def list_but_ppg_records(raw_root: str | Path) -> list[str]:
    root = Path(raw_root) / "butppg"
    return sorted(p.stem for p in root.glob("*.hea"))


def load_but_ppg_record(
    raw_root: str | Path, record: str
) -> dict[str, np.ndarray | float]:
    rec = wfdb.rdrecord(str(Path(raw_root) / "butppg" / record))
    ppg = rec.p_signal[:, 0].astype(np.float64)
    return {"ppg": ppg, "fs": float(rec.fs)}


# --- PPG-DaLiA ----------------------------------------------------------------


PPG_DALIA_SUBJECTS: tuple[str, ...] = tuple(f"S{i}" for i in range(1, 16))


def download_ppg_dalia(raw_root: str | Path) -> Path:
    """Check that PPG-DaLiA has been manually downloaded and extracted.

    PPG-DaLiA is not on PhysioNet. Download the ZIP from::

        https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip

    and place it (or the extracted ``PPG_FieldStudy/`` directory) under
    ``raw_root/ppg_dalia/``. This function auto-extracts the ZIP if it finds
    one, and otherwise raises a helpful error.
    """
    root = Path(raw_root) / "ppg_dalia"
    root.mkdir(parents=True, exist_ok=True)

    # Already extracted?
    if (root / "PPG_FieldStudy").exists():
        return root
    # ZIP present but not extracted?
    for candidate in (root / "ppg+dalia.zip", root / "PPG_FieldStudy.zip"):
        if candidate.exists():
            with zipfile.ZipFile(candidate) as zf:
                zf.extractall(root)
            # Some zips nest an inner zip; handle that case too.
            inner = root / "PPG_FieldStudy.zip"
            if inner.exists() and not (root / "PPG_FieldStudy").exists():
                with zipfile.ZipFile(inner) as zf:
                    zf.extractall(root)
            if (root / "PPG_FieldStudy").exists():
                return root

    raise FileNotFoundError(
        "PPG-DaLiA not found. Download it manually from\n"
        f"    {PPG_DALIA_URL}\n"
        f"and place the ZIP (or extracted 'PPG_FieldStudy/') at {root}."
    )


def load_ppg_dalia_subject(
    raw_root: str | Path, subject: str
) -> dict[str, np.ndarray | float]:
    """Read one PPG-DaLiA subject's wrist signals + chest-ECG HR ground truth.

    Returns a dict with keys:
        ``ppg`` (T,) wrist BVP @ 64 Hz
        ``accel`` (3, T_acc) wrist 3-axis accel @ 32 Hz
        ``activity`` (N_2s,) per-2-second activity label
        ``label_hr`` (N_2s,) per-2-second gold-standard HR (bpm) from chest ECG
        ``fs_ppg`` float
        ``fs_accel`` float
    """
    if subject not in PPG_DALIA_SUBJECTS:
        raise ValueError(f"unknown PPG-DaLiA subject {subject!r}")
    pkl = Path(raw_root) / "ppg_dalia" / "PPG_FieldStudy" / subject / f"{subject}.pkl"
    if not pkl.exists():
        raise FileNotFoundError(f"expected pickle at {pkl}")
    with pkl.open("rb") as f:
        data = pickle.load(f, encoding="latin1")

    wrist = data["signal"]["wrist"]
    return {
        "ppg": np.asarray(wrist["BVP"], dtype=np.float64).squeeze(),
        "accel": np.asarray(wrist["ACC"], dtype=np.float64).T,  # (3, T_acc)
        "activity": np.asarray(data["activity"], dtype=np.int64).squeeze(),
        "label_hr": np.asarray(data["label"], dtype=np.float64).squeeze(),
        "fs_ppg": PPG_DALIA_FS,
        "fs_accel": PPG_DALIA_ACC_FS,
    }


def standard_ppg_dalia_splits(seed: int = 0) -> dict[str, list[str]]:
    """Subject-wise split of the 15 PPG-DaLiA subjects (70/15/15)."""
    rng = np.random.default_rng(seed)
    subjects = list(PPG_DALIA_SUBJECTS)
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = int(round(0.70 * n))  # 10
    n_val = int(round(0.15 * n))  # 2 (rounding down; test gets 3)
    train = sorted(subjects[:n_train])
    val = sorted(subjects[n_train : n_train + n_val])
    test = sorted(subjects[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


# --- windowing (shared with ECG; duplicated here for no-cross-import) ---------


def iter_windows(
    signal: np.ndarray, window: int, stride: int | None = None
) -> Iterator[np.ndarray]:
    if stride is None:
        stride = window
    for start in range(0, signal.size - window + 1, stride):
        yield signal[start : start + window]
