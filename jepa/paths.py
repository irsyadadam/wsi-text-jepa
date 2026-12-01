"""Project locations. Every path can be overridden with an environment variable; defaults are folders in the repo.

    STORE_DIR  TCGA trajectory store with {train,val}/ splits (input; not included)       default: data/store
    BENCH_DIR  benchmark folds and labels: PIBD/, ICFNet/ (see benchmarks/README.md)       default: benchmarks
    EMB_DIR    frozen-encoder outputs written by embed_wsi / embed_text / pack / splits    default: embeddings
    RUNS_DIR   JEPA checkpoints and probe results                                           default: runs
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("STORE_DIR", REPO / "data" / "store"))
SPLITS = Path(os.environ.get("BENCH_DIR", REPO / "benchmarks"))
EMB = Path(os.environ.get("EMB_DIR", REPO / "embeddings"))
RUNS = Path(os.environ.get("RUNS_DIR", REPO / "runs"))
TOKENIZER = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")  # tokenizer the store's text ids use
