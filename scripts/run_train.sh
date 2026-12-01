#!/usr/bin/env bash
# JEPA folds 0..3 in parallel (one per GPU), then fold 4, then the JEPA probe.
# Extra args go to every jepa.train call (e.g. --epochs 100).
set -uo pipefail
L=${LOG_DIR:-logs}; mkdir -p "$L"
NG=$(nvidia-smi -L | wc -l)
echo "[$(date +%T)] JEPA folds 0..$((NG - 1))"
PIDS=()
for k in $(seq 0 $((NG - 1))); do
  python -m jepa.train --fold "$k" --gpu "$k" "$@" > "$L/train_fold$k.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || echo "a fold failed (pid $p)"; done
for k in $(seq "$NG" 4); do
  echo "[$(date +%T)] JEPA fold $k"
  python -m jepa.train --fold "$k" --gpu 0 "$@" > "$L/train_fold$k.log" 2>&1 || echo "fold $k failed"
done
echo "[$(date +%T)] JEPA probe"
python -m jepa.probe --tag jepa --gpu 0 > "$L/probe_jepa.log" 2>&1
tail -25 "$L/probe_jepa.log"
echo "[$(date +%T)] TRAIN_DONE"
