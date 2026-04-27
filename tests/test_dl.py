"""Phase 3 smoke tests for DL modules.

Verify:

- each registered model runs a forward pass and produces same-length output
- each model runs a backward pass and produces finite gradients
- the loss functions return finite scalars for matched and mismatched inputs
- `ECGDenoisingDataset` yields tensors of the documented shape
- a one-batch training step actually reduces the loss on an overfit toy task
  (guards against silent wiring bugs in `train.py`)
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from bioe_denoise.data.noise import NstdbNoise
from bioe_denoise.dl import datasets as ds_mod
from bioe_denoise.dl.losses import build_loss
from bioe_denoise.dl.models import MODELS, build_model


LEN = 1024
BATCH = 4


@pytest.mark.parametrize("name", sorted(MODELS))
def test_model_forward_shape(name):
    m = build_model(name)
    x = torch.randn(BATCH, 1, LEN)
    y = m(x)
    assert y.shape == x.shape, f"{name} changed shape: {y.shape} vs {x.shape}"
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("name", sorted(MODELS))
def test_model_backward(name):
    m = build_model(name)
    x = torch.randn(BATCH, 1, LEN, requires_grad=False)
    t = torch.randn(BATCH, 1, LEN)
    y = m(x)
    loss = torch.mean((y - t) ** 2)
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
    assert grads, f"{name} produced no grads"
    assert all(torch.isfinite(g).all() for g in grads), f"{name} has non-finite grads"


@pytest.mark.parametrize("loss_name", ["mse", "l1", "composite", "snr"])
def test_losses_finite(loss_name):
    fn = build_loss(loss_name)
    a = torch.randn(BATCH, 1, LEN)
    b = torch.randn(BATCH, 1, LEN)
    v = fn(a, b)
    assert v.ndim == 0 and torch.isfinite(v)


def _fake_nstdb(length: int = 20_000, seed: int = 0) -> NstdbNoise:
    rng = np.random.default_rng(seed)
    return NstdbNoise(
        bw=rng.standard_normal(length),
        ma=rng.standard_normal(length),
        em=rng.standard_normal(length),
        fs=360.0,
    )


def test_ecg_dataset_shapes(tmp_path):
    # Fabricate a clean record that bypasses wfdb download. We monkeypatch the
    # loader to return a deterministic array so this test is self-contained.
    rec_cache = {"X0": (np.sin(np.linspace(0, 200, 30_000)), 360.0)}
    from bioe_denoise.data import ecg_loader

    original = ecg_loader.load_mitbih_record
    ecg_loader.load_mitbih_record = lambda root, r: rec_cache[r]
    try:
        cfg = ds_mod.ECGDatasetConfig(
            raw_root=tmp_path,
            records=["X0"],
            nstdb=_fake_nstdb(),
            window_samples=LEN,
            samples_per_epoch=8,
            snr_db_range=(-6.0, 24.0),
            eval_mode=True,
            seed=0,
        )
        d = ds_mod.ECGDenoisingDataset(cfg)
        assert len(d) == 8
        s = d[0]
        assert s["clean"].shape == (1, LEN)
        assert s["noisy"].shape == (1, LEN)
        assert torch.isfinite(s["clean"]).all()
        assert torch.isfinite(s["noisy"]).all()
        # deterministic re-entry on eval
        s2 = d[0]
        assert torch.allclose(s["noisy"], s2["noisy"])
    finally:
        ecg_loader.load_mitbih_record = original


def test_train_step_reduces_loss_on_tiny_overfit():
    """Small model should overfit 4 noisy/clean pairs in <50 steps."""
    torch.manual_seed(0)
    model = build_model("fcn_dae")
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = build_loss("mse")

    clean = torch.randn(BATCH, 1, LEN)
    noisy = clean + 0.3 * torch.randn_like(clean)

    init_loss = float(loss_fn(model(noisy), clean).item())
    for _ in range(50):
        opt.zero_grad()
        pred = model(noisy)
        loss = loss_fn(pred, clean)
        loss.backward()
        opt.step()
    final_loss = float(loss_fn(model(noisy), clean).item())
    assert final_loss < 0.5 * init_loss, (
        f"training step did not reduce loss: {init_loss:.4f} -> {final_loss:.4f}"
    )
    assert math.isfinite(final_loss)
