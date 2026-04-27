"""YAML-driven training loop.

Reads a config dict (see :func:`load_config`), builds a dataset + model +
optimizer, trains for ``epochs`` with early stopping on validation RMSE, and
saves the best checkpoint to ``results/checkpoints/<name>.pt``.

Config shape::

    name: ecg_fcndae
    dataset:
        modality: ecg            # or 'ppg'
        raw_root: data/raw
        window_samples: 1024
        snr_db_range: [-6, 24]
        noise_kinds: [bw, ma, em]
        samples_per_epoch: 4096
    model:
        name: fcn_dae
        kwargs: {channels: [40, 20, 20, 20, 40], kernel: 16}
    optim:
        name: adam
        lr: 1e-3
        weight_decay: 0.0
    loss: mse
    training:
        batch_size: 64
        epochs: 30
        val_samples: 512
        patience: 5
        device: auto             # 'cuda' | 'cpu' | 'auto'
        seed: 0
        num_workers: 2
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from bioe_denoise.data import ecg_loader
from bioe_denoise.data.splits import subject_wise_split
from bioe_denoise.dl.datasets import (
    ECGDatasetConfig,
    ECGDenoisingDataset,
    PPGDatasetConfig,
    PPGDenoisingDataset,
)
from bioe_denoise.dl.losses import build_loss
from bioe_denoise.dl.models import build_model


# --- config ------------------------------------------------------------------


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --- dataset builders --------------------------------------------------------


def _build_ecg_datasets(ds_cfg: dict[str, Any], seed: int) -> tuple[torch.utils.data.Dataset, torch.utils.data.Dataset]:
    raw_root = Path(ds_cfg["raw_root"])
    ecg_loader.download_mitbih_nstdb(raw_root)
    splits = ecg_loader.standard_subject_splits(seed=seed)
    nstdb = ecg_loader.load_nstdb_noises(raw_root)

    base = dict(
        raw_root=raw_root,
        nstdb=nstdb,
        window_samples=ds_cfg.get("window_samples", 1024),
        snr_db_range=tuple(ds_cfg.get("snr_db_range", (-6.0, 24.0))),
        noise_kinds=tuple(ds_cfg.get("noise_kinds", ("bw", "ma", "em"))),
    )
    train_cfg = ECGDatasetConfig(
        records=splits["train"],
        samples_per_epoch=ds_cfg.get("samples_per_epoch", 4096),
        eval_mode=False, seed=seed, **base,
    )
    val_cfg = ECGDatasetConfig(
        records=splits["val"],
        samples_per_epoch=ds_cfg.get("val_samples", 512),
        eval_mode=True, seed=seed + 1, **base,
    )
    return ECGDenoisingDataset(train_cfg), ECGDenoisingDataset(val_cfg)


def _build_ppg_datasets(ds_cfg: dict[str, Any], seed: int):
    """Thin wrapper — expects caller to provide clean_signals/accel lists already."""
    train_cfg = PPGDatasetConfig(
        clean_signals=ds_cfg["train_clean"],
        accel_signals=ds_cfg.get("train_accel"),
        window_samples=ds_cfg.get("window_samples", 2048),
        snr_db_range=tuple(ds_cfg.get("snr_db_range", (-6.0, 12.0))),
        samples_per_epoch=ds_cfg.get("samples_per_epoch", 4096),
        eval_mode=False, seed=seed,
    )
    val_cfg = PPGDatasetConfig(
        clean_signals=ds_cfg["val_clean"],
        accel_signals=ds_cfg.get("val_accel"),
        window_samples=ds_cfg.get("window_samples", 2048),
        snr_db_range=tuple(ds_cfg.get("snr_db_range", (-6.0, 12.0))),
        samples_per_epoch=ds_cfg.get("val_samples", 512),
        eval_mode=True, seed=seed + 1,
    )
    return PPGDenoisingDataset(train_cfg), PPGDenoisingDataset(val_cfg)


# --- training loop -----------------------------------------------------------


@dataclass
class TrainResult:
    best_epoch: int
    best_val_rmse: float
    best_path: Path
    history: list[dict[str, float]]


def _rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return math.sqrt(float(torch.mean((pred - target) ** 2)))


def train_from_config(cfg: dict[str, Any], out_dir: str | Path) -> TrainResult:
    name = cfg["name"]
    training = cfg["training"]
    seed = int(training.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = _resolve_device(training.get("device", "auto"))

    ds_cfg = cfg["dataset"]
    modality = ds_cfg["modality"]
    if modality == "ecg":
        train_ds, val_ds = _build_ecg_datasets(ds_cfg, seed)
    elif modality == "ppg":
        train_ds, val_ds = _build_ppg_datasets(ds_cfg, seed)
    else:
        raise ValueError(f"unknown modality {modality!r}")

    num_workers = int(training.get("num_workers", 0))
    train_dl = DataLoader(train_ds, batch_size=int(training["batch_size"]),
                          shuffle=True, num_workers=num_workers, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=int(training["batch_size"]),
                        shuffle=False, num_workers=num_workers)

    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {})).to(device)
    loss_fn = build_loss(cfg.get("loss", "mse"))

    opt_cfg = cfg.get("optim", {"name": "adam", "lr": 1e-3})
    if opt_cfg["name"].lower() == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=float(opt_cfg["lr"]),
                               weight_decay=float(opt_cfg.get("weight_decay", 0.0)))
    elif opt_cfg["name"].lower() == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["lr"]),
                                weight_decay=float(opt_cfg.get("weight_decay", 1e-4)))
    else:
        raise ValueError(f"unknown optimizer {opt_cfg['name']!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / f"{name}.pt"

    patience = int(training.get("patience", 5))
    epochs = int(training["epochs"])
    best_val = float("inf")
    best_epoch = -1
    history: list[dict[str, float]] = []
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_losses = []
        for batch in train_dl:
            noisy = batch["noisy"].to(device, non_blocking=True)
            clean = batch["clean"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(noisy)
            loss = loss_fn(pred, clean)
            loss.backward()
            opt.step()
            tr_losses.append(float(loss.detach()))
        tr_loss = float(np.mean(tr_losses))

        model.eval()
        val_rmses = []
        with torch.no_grad():
            for batch in val_dl:
                noisy = batch["noisy"].to(device)
                clean = batch["clean"].to(device)
                pred = model(noisy)
                val_rmses.append(_rmse(pred, clean))
        val_rmse = float(np.mean(val_rmses))
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_rmse": val_rmse,
                        "secs": time.time() - t0})
        print(f"[{name}] epoch {epoch:3d}  train_loss={tr_loss:.4e}  val_rmse={val_rmse:.4e}  "
              f"({history[-1]['secs']:.1f}s)")

        if val_rmse < best_val - 1e-6:
            best_val = val_rmse
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_name": cfg["model"]["name"],
                "model_kwargs": cfg["model"].get("kwargs", {}),
                "state_dict": model.state_dict(),
                "config": cfg,
                "val_rmse": val_rmse,
                "epoch": epoch,
            }, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{name}] early stop at epoch {epoch}")
                break

    # Persist history next to the checkpoint so the report generator can
    # plot learning curves without having to parse stdout logs.
    with (out_dir / f"{name}_history.json").open("w") as f:
        json.dump({"name": name, "best_epoch": best_epoch,
                   "best_val_rmse": best_val, "history": history}, f, indent=2)

    return TrainResult(best_epoch=best_epoch, best_val_rmse=best_val,
                       best_path=best_path, history=history)
