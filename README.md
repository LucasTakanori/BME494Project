# ECG & PPG Denoising: Classical vs Deep Learning

Comparison of classical DSP and deep-learning approaches for cleaning ECG and PPG
signals. Evaluated on MIT-BIH + NSTDB (ECG) and PPG-DaLiA / BIDMC / BUT PPG (PPG),
across reconstruction, downstream physiological features, and runtime cost.

## Quickstart

```bash
# From /home/lucas_takanori/BIOE (where .venv lives)
source .venv/bin/activate
pip install -e Project

# Download + cache datasets
python -m bioe_denoise.cli prepare --dataset mitbih-nstdb
python -m bioe_denoise.cli prepare --dataset bidmc
python -m bioe_denoise.cli prepare --dataset ppg-dalia

# Train a model (examples)
python -m bioe_denoise.cli train --config configs/ecg_fcndae.yaml
python -m bioe_denoise.cli train --config configs/ppg_unet.yaml

# Evaluate
python -m bioe_denoise.cli evaluate --config configs/ecg_fcndae.yaml
```

## Layout

```
src/bioe_denoise/      package code (data, classical, dl, eval)
notebooks/             walkthroughs per phase
configs/               YAML run configs for training
data/                  raw/ and processed/ (gitignored)
results/               checkpoints, figures, metric tables
report/                final write-up
tests/                 smoke tests
```

## References

The methods are grounded in the literature captured in the plan at
`.claude/plans/i-want-to-create-toasty-mist.md`. Key anchors:

- Chiang et al. 2019 — FCN-DAE for ECG denoising
- Romero et al. 2021 — DeepFilter multipath FCN
- Antczak 2018 — DRNN for ECG
- Elgendi 2016 — PPG SQIs
- Liang et al. 2018 — optimal PPG Chebyshev-II filter
- Reiss et al. 2019 — Deep PPG (PPG-DaLiA)
- Chatterjee et al. 2020 — review of ECG denoising techniques
