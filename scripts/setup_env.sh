#!/usr/bin/env bash
# Python environment. Keeps an existing CUDA torch (system site-packages) and forbids pip from replacing it.
# Usage: VENV=.venv bash scripts/setup_env.sh
set -euo pipefail
VENV=${VENV:-.venv}
PY=${PYTHON:-python3}
[ -d "$VENV" ] || uv venv --system-site-packages -p "$PY" "$VENV"
TORCH=$($PY -c "import torch;print(torch.__version__.split('+')[0])")
TV=$($PY -c "import torchvision;print(torchvision.__version__.split('+')[0])" 2>/dev/null || true)
CONS=$(mktemp)
{ echo "torch==$TORCH"; [ -n "$TV" ] && echo "torchvision==$TV"; } > "$CONS"
uv pip install -p "$VENV/bin/python" -c "$CONS" \
  litdata imagecodecs zstandard "timm>=1.0" "transformers>=4.51" huggingface_hub accelerate \
  pandas pyarrow scikit-survival tqdm
"$VENV/bin/python" -c "import torch, litdata, transformers, timm, sksurv; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
