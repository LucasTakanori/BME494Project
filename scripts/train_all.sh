#!/usr/bin/env bash
# Train + evaluate every remaining config sequentially.
#
# Usage:
#   bash scripts/train_all.sh                    # ECG models only (default)
#   bash scripts/train_all.sh --with-ppg         # also train PPG models (requires BIDMC)
#   bash scripts/train_all.sh --force            # retrain even if checkpoint exists
#
# Writes per-run logs to results/logs/<name>.log and appends a progress line to
# results/logs/train_all.summary. Safe to run via nohup or `tmux` — each run is
# a fully separate python process, so a crash in one does not affect the others.

set -u  # -e intentionally omitted so one failing run doesn't kill the rest

FORCE=0
WITH_PPG=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    --with-ppg) WITH_PPG=1 ;;
    -h|--help)
      grep '^#' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "unknown arg: $arg" >&2
      exit 2 ;;
  esac
done

CONFIGS=(
  configs/ecg_unet.yaml
  configs/ecg_deepfilter.yaml
  configs/ecg_drnn.yaml
)
if [[ $WITH_PPG -eq 1 ]]; then
  CONFIGS+=(configs/ppg_unet.yaml configs/ppg_drnn.yaml)
fi

LOG_DIR="results/logs"
CKPT_DIR="results/checkpoints"
TABLES_DIR="results/tables"
SUMMARY="$LOG_DIR/train_all.summary"
mkdir -p "$LOG_DIR" "$CKPT_DIR" "$TABLES_DIR"

stamp() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

run_one() {
  local cfg="$1"
  # Extract `name:` from the YAML without requiring a YAML parser on the CLI.
  local name
  name=$(awk '/^name:/ {print $2; exit}' "$cfg")
  local log="$LOG_DIR/${name}.log"
  local ckpt="$CKPT_DIR/${name}.pt"

  if [[ -f "$ckpt" && $FORCE -eq 0 ]]; then
    echo "[$(stamp)] SKIP $name (checkpoint exists; pass --force to retrain)" | tee -a "$SUMMARY"
    return 0
  fi

  echo "[$(stamp)] TRAIN $name -> $log" | tee -a "$SUMMARY"
  python -u -m bioe_denoise train --config "$cfg" --out-dir "$CKPT_DIR" >>"$log" 2>&1
  local train_rc=$?
  if [[ $train_rc -ne 0 ]]; then
    echo "[$(stamp)] FAIL $name (train exit=$train_rc)" | tee -a "$SUMMARY"
    return 1
  fi

  echo "[$(stamp)] EVAL  $name" | tee -a "$SUMMARY"
  python -u -m bioe_denoise evaluate \
    --config "$cfg" --out-dir "$CKPT_DIR" --tables-dir "$TABLES_DIR" \
    >>"$log" 2>&1
  local eval_rc=$?
  if [[ $eval_rc -ne 0 ]]; then
    echo "[$(stamp)] FAIL $name (eval exit=$eval_rc)" | tee -a "$SUMMARY"
    return 1
  fi

  # Extract the -6 dB dSNR row for the summary
  local dsnr6
  dsnr6=$(awk -F, 'NR>1 && $1 == "-6.0" {printf "%.2f", $3; exit}' "$TABLES_DIR/${name}.csv" 2>/dev/null)
  echo "[$(stamp)] DONE  $name  dSNR@-6dB=${dsnr6:-?} dB" | tee -a "$SUMMARY"
}

echo "[$(stamp)] START (${#CONFIGS[@]} configs, force=$FORCE, with_ppg=$WITH_PPG)" | tee -a "$SUMMARY"
for cfg in "${CONFIGS[@]}"; do
  if [[ ! -f "$cfg" ]]; then
    echo "[$(stamp)] MISS  $cfg (skipping)" | tee -a "$SUMMARY"
    continue
  fi
  run_one "$cfg"
done
echo "[$(stamp)] FINISH" | tee -a "$SUMMARY"
echo
echo "Summary table:"
for cfg in "${CONFIGS[@]}"; do
  name=$(awk '/^name:/ {print $2; exit}' "$cfg" 2>/dev/null)
  csv="$TABLES_DIR/${name}.csv"
  if [[ -f "$csv" ]]; then
    dsnr6=$(awk -F, 'NR>1 && $1 == "-6.0" {printf "%.2f", $3; exit}' "$csv")
    printf "  %-20s dSNR@-6dB = %s dB\n" "$name" "${dsnr6:-?}"
  fi
done
