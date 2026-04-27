"""Subject-wise train/val/test splitting utilities.

Leakage across splits (same patient appearing in both train and test) is the
single most common way ECG/PPG denoising benchmarks get inflated. Every
dataset loader in this project routes through :func:`subject_wise_split`, and
:func:`assert_disjoint` is used in tests to make the guarantee auditable.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def subject_wise_split(
    subjects: Sequence[str],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, list[str]]:
    """Split a list of subject IDs into train/val/test by identity.

    Ratios must sum to 1 (within 1e-6). Subjects are shuffled deterministically
    by ``seed`` and partitioned with rounding that guarantees every subject
    appears exactly once across the three splits.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios} sum={sum(ratios)}")
    subjects = list(subjects)
    if len(subjects) < 3:
        raise ValueError("need at least 3 subjects to form three splits")

    rng = np.random.default_rng(seed)
    order = list(subjects)
    rng.shuffle(order)

    n = len(order)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    # guarantee test gets at least one
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1)

    train = sorted(order[:n_train])
    val = sorted(order[n_train : n_train + n_val])
    test = sorted(order[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def assert_disjoint(splits: dict[str, list[str]]) -> None:
    """Raise ValueError if any subject appears in more than one split."""
    seen: dict[str, str] = {}
    for name, members in splits.items():
        for m in members:
            if m in seen:
                raise ValueError(
                    f"subject {m!r} appears in both {seen[m]!r} and {name!r}"
                )
            seen[m] = name
