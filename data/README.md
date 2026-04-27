# Datasets

All raw downloads go under `raw/`; processed/cached windows go under `processed/`.
Both subdirectories are gitignored.

## ECG

### MIT-BIH Arrhythmia Database (MITDB)
- Source: PhysioNet, `mitdb`
- 48 half-hour two-channel ambulatory ECG recordings, 360 Hz
- Downloaded via `wfdb.dl_database('mitdb', ...)`

### MIT-BIH Noise Stress Test Database (NSTDB)
- Source: PhysioNet, `nstdb`
- Provides 3 noise records (`bw`, `ma`, `em`) at 360 Hz — baseline wander,
  muscle/EMG artifact, electrode motion
- Mixed into clean MIT-BIH records at target input SNR (see `bioe_denoise.data.noise`)

## PPG

### PPG-DaLiA
- Source: UCI / PhysioNet
- 15 subjects performing 8 activities; wrist PPG @ 64 Hz + tri-axial accelerometer +
  chest ECG (for HR ground truth)
- Primary PPG training / evaluation set (has realistic motion artifacts)

### BIDMC PPG and Respiration Dataset
- Source: PhysioNet, `bidmc`
- 53 ICU recordings, 125 Hz PPG + ECG, generally clean
- Used as clean reference for synthetic-noise benchmark (reconstruction metrics)

### BUT PPG
- Source: PhysioNet, `butppg`
- 3888 10-second finger PPG recordings with quality labels
- Used for SQI calibration and as an additional real-world test set

## Preparation

```bash
python -m bioe_denoise.cli prepare --dataset mitbih-nstdb
python -m bioe_denoise.cli prepare --dataset bidmc
python -m bioe_denoise.cli prepare --dataset ppg-dalia
python -m bioe_denoise.cli prepare --dataset but-ppg
```

Each `prepare` command is idempotent: it skips downloads when raw files already
exist and regenerates the `processed/*.h5` cache when loader code changes.
