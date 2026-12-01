"""Print the structure of a few TCGA trajectory items: stream shapes, decoded text, tile metadata, target."""

import sys

import torch
from litdata import StreamingDataset
from transformers import AutoTokenizer

from .paths import STORE, TOKENIZER
from .codec import load_extras


def show(x, pad="  "):
    if isinstance(x, dict):
        for k, v in x.items():
            if torch.is_tensor(v):
                print(f"{pad}{k}: {tuple(v.shape)} {v.dtype}" + (f" {v[:8].tolist()}" if v.ndim == 1 and v.numel() else ""))
            elif isinstance(v, dict):
                print(f"{pad}{k}:"); show(v, pad + "  ")
            else:
                print(f"{pad}{k}: {type(v).__name__} {str(v)[:200]}")


def main(split="train", n=2):
    ds = StreamingDataset(str(STORE / split))
    print(split, "items:", len(ds))
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    for i in range(int(n)):
        item = ds[i]
        print("=" * 100, "\npatient", item["patient_id"], "landmarks", item["landmarks"].tolist())
        show(item["record"])
        ehr = item["record"]["ehr"]
        cu = ehr["cu_seqlens"]
        for r in range(len(cu) - 1):
            ids = ehr["input_ids"][cu[r]:cu[r + 1]].tolist()
            print(f"--- ehr record {r} kind={int(ehr['kind'][r])} day={int(ehr['days_offset'][r])} tokens={len(ids)}")
            print(tok.decode(ids)[:1500])
        p = item["record"]["pathology"]
        if p["kind"].numel():
            print("--- pathology: n", p["kind"].numel(), "unique asset_id", torch.unique(p["asset_id"]).numel(),
                  "kinds", torch.unique(p["kind"]).tolist(), "shape0", p["shape"][0].tolist())
            print("image_info[:3]", p["image_info"][:3])
        ex = load_extras(item["extras"])
        print("--- extras[-1] target:", {k: v for k, v in ex[-1]["target"].items()} if isinstance(ex[-1]["target"], dict) else ex[-1]["target"])


if __name__ == "__main__":
    main(*sys.argv[1:])
