#!/usr/bin/env bash
# One H-optimus-0 process per GPU, ~95% VRAM each. Extra args go to every rank (e.g. --limit 400 --tag wsi_smoke).
set -euo pipefail
NG=$(nvidia-smi -L | wc -l)
WORKERS=${WORKERS:-16}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # tokenizer + model are cached; 100+ workers must not hit the Hub
L=${LOG_DIR:-logs}; mkdir -p "$L"
for r in $(seq 0 $((NG - 1))); do
  python -m jepa.embed_wsi --rank "$r" --world "$NG" --workers "$WORKERS" "$@" > "$L/embed_wsi_r$r.log" 2>&1 &
done
wait
echo "all ranks done"
