"""Command-line entrypoint: ``python -m bioe_denoise <command> [args]``.

Commands:

- ``prepare --dataset {mitbih-nstdb,bidmc,but-ppg,ppg-dalia}`` — download
  the named benchmark into ``data/raw`` (PPG-DaLiA must be obtained manually;
  this command just verifies presence and extracts).
- ``train --config path/to/cfg.yaml [--out-dir results/checkpoints]`` —
  train a model end-to-end.
- ``evaluate --config path/to/cfg.yaml [--checkpoint ...]`` — run
  reconstruction + complexity metrics on the eval split and write a CSV row
  to ``results/tables/<name>.csv``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from bioe_denoise.data import ecg_loader, ppg_loader
from bioe_denoise.dl.train import load_config, train_from_config


def _cmd_prepare(args: argparse.Namespace) -> int:
    raw_root = Path(args.raw_root)
    ds = args.dataset
    if ds == "mitbih-nstdb":
        ecg_loader.download_mitbih_nstdb(raw_root)
    elif ds == "bidmc":
        ppg_loader.download_bidmc(raw_root)
    elif ds == "but-ppg":
        ppg_loader.download_but_ppg(raw_root)
    elif ds == "ppg-dalia":
        ppg_loader.download_ppg_dalia(raw_root)
    else:
        raise ValueError(f"unknown dataset {ds!r}")
    print(f"[prepare] {ds} ready under {raw_root}")
    return 0


def _inject_ppg_signals(cfg: dict, raw_root: Path) -> None:
    """For PPG configs, load BIDMC clean signals + PPG-DaLiA accel and inject into cfg['dataset']."""
    ppg_loader.download_bidmc(raw_root)
    records = ppg_loader.list_bidmc_records(raw_root)
    if not records:
        raise RuntimeError("no BIDMC records found; run 'prepare --dataset bidmc' first")
    signals = []
    for r in records:
        d = ppg_loader.load_bidmc_record(raw_root, r)
        if "ppg" in d:
            signals.append(d["ppg"])
    # Subject-wise: first 70% train, next 15% val
    n = len(signals)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    cfg["dataset"]["train_clean"] = signals[:n_train]
    cfg["dataset"]["val_clean"] = signals[n_train : n_train + n_val]
    # accel optional — leave unset (dataset falls back to Gaussian noise)
    cfg["dataset"].setdefault("train_accel", None)
    cfg["dataset"].setdefault("val_accel", None)


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if cfg["dataset"]["modality"] == "ppg":
        _inject_ppg_signals(cfg, Path(args.raw_root))
    result = train_from_config(cfg, out_dir=args.out_dir)
    print(f"[train] best epoch={result.best_epoch}  val_rmse={result.best_val_rmse:.4e}")
    print(f"[train] checkpoint: {result.best_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from bioe_denoise.dl.infer import load_checkpoint
    from bioe_denoise.eval.complexity import summarise as complexity_summarise
    from bioe_denoise.eval.reconstruction import aggregate_by_snr, all_metrics

    cfg = load_config(args.config)
    name = cfg["name"]
    ckpt_path = args.checkpoint or Path(args.out_dir) / f"{name}.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(ckpt_path, device=device)

    ds_cfg = dict(cfg["dataset"])
    seed = int(cfg.get("training", {}).get("seed", 0))
    if ds_cfg["modality"] == "ecg":
        from bioe_denoise.dl.train import _build_ecg_datasets
        _, eval_ds = _build_ecg_datasets(ds_cfg, seed)
    else:
        _inject_ppg_signals(cfg, Path(args.raw_root))
        from bioe_denoise.dl.train import _build_ppg_datasets
        _, eval_ds = _build_ppg_datasets(cfg["dataset"], seed)

    input_snrs: list[float] = []
    metrics_list = []
    with torch.no_grad():
        for i in range(len(eval_ds)):
            sample = eval_ds[i]
            noisy = sample["noisy"].unsqueeze(0).to(device)
            clean = sample["clean"].unsqueeze(0).to(device)
            pred = model(noisy)
            m = all_metrics(
                clean.squeeze().cpu().numpy(),
                noisy.squeeze().cpu().numpy(),
                pred.squeeze().cpu().numpy(),
            )
            input_snrs.append(float(sample["snr_db_in"]))
            metrics_list.append(m)

    keys = ("snr_db_out", "snr_improvement_db", "rmse", "prd", "cosine", "mad")
    per_key_buckets = {k: aggregate_by_snr(input_snrs, metrics_list, key=k) for k in keys}
    snr_buckets = sorted(per_key_buckets["snr_improvement_db"].keys())

    comp = complexity_summarise(model, length=int(ds_cfg.get("window_samples", 1024)))

    out_dir = Path(args.tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{name}.csv"
    fields = ["snr_db_in_bucket", *keys, "params", "macs",
              "latency_mean_ms", "latency_p50_ms", "latency_p95_ms"]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for bucket in snr_buckets:
            row = {"snr_db_in_bucket": bucket,
                   **{k: per_key_buckets[k][bucket] for k in keys},
                   "params": comp.params, "macs": comp.macs,
                   "latency_mean_ms": comp.latency_mean_ms,
                   "latency_p50_ms": comp.latency_p50_ms,
                   "latency_p95_ms": comp.latency_p95_ms}
            w.writerow(row)
    print(f"[evaluate] wrote {out_csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bioe_denoise")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="download a benchmark dataset")
    pp.add_argument("--dataset", required=True,
                    choices=["mitbih-nstdb", "bidmc", "but-ppg", "ppg-dalia"])
    pp.add_argument("--raw-root", default="data/raw")
    pp.set_defaults(func=_cmd_prepare)

    pt = sub.add_parser("train", help="train a model from a YAML config")
    pt.add_argument("--config", required=True)
    pt.add_argument("--out-dir", default="results/checkpoints")
    pt.add_argument("--raw-root", default="data/raw")
    pt.set_defaults(func=_cmd_train)

    pe = sub.add_parser("evaluate", help="evaluate a trained checkpoint")
    pe.add_argument("--config", required=True)
    pe.add_argument("--checkpoint", default=None)
    pe.add_argument("--out-dir", default="results/checkpoints")
    pe.add_argument("--tables-dir", default="results/tables")
    pe.add_argument("--raw-root", default="data/raw")
    pe.set_defaults(func=_cmd_evaluate)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
