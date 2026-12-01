#!/usr/bin/env bash
# After embed_wsi_all.sh: text pass -> splits -> pack -> audit -> 5 JEPA folds -> probes. Logs in $LOG_DIR.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
L=${LOG_DIR:-logs}; mkdir -p "$L"
NG=$(nvidia-smi -L | wc -l)

echo "[$(date +%T)] text pass"
for r in $(seq 0 $((NG - 1))); do
  python -m jepa.embed_text --rank "$r" --world "$NG" > "$L/embed_text_r$r.log" 2>&1 &
done
wait
grep -h "docs done" "$L"/embed_text_r*.log

echo "[$(date +%T)] splits + pack + audit"
python -m jepa.splits > "$L/splits.log" 2>&1
python -m jepa.pack > "$L/pack.log" 2>&1 && tail -1 "$L/pack.log"
python -m jepa.text_audit > "$L/text_audit.log" 2>&1 || true

echo "[$(date +%T)] raw-embedding probe (CPU) + JEPA folds 0..$((NG - 1))"
python -m jepa.probe --raw-only > "$L/probe_raw.log" 2>&1 &
RAW=$!
PIDS=()
for k in $(seq 0 $((NG - 1))); do
  python -m jepa.train --fold "$k" --gpu "$k" > "$L/train_fold$k.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || echo "a fold failed (pid $p)"; done
for k in $(seq "$NG" 4); do
  echo "[$(date +%T)] JEPA fold $k"
  python -m jepa.train --fold "$k" --gpu 0 > "$L/train_fold$k.log" 2>&1
done
wait
echo "[$(date +%T)] JEPA probe"
python -m jepa.probe --tag jepa --gpu 0 > "$L/probe_jepa.log" 2>&1
tail -20 "$L/probe_jepa.log"
echo "[$(date +%T)] PIPELINE_DONE"
