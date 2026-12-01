"""Pass 2 (GPU): Qwen3-Embedding-8B embeddings of each patient's clinical text (EHR stream).

Input: the patients.jsonl parts written by embed_wsi (they carry the decoded EHR records).
Text unit = a <=256-token window of one EHR record (short records = one window; long reports = several).
Each record is embedded as a document (no instruction prefix, per the Qwen3-Embedding card), last-token pooled,
L2-normalised. A whole-document embedding (records joined by newlines) is also stored for the linear-probe baseline.

Outputs (EMB/text/rank<r>.*):
    rec_emb.npy   float16 [n_chunks, 4096]
    records.parquet  patient_id, rec_idx, chunk, kind, day, n_tokens (row order = rec_emb)
    doc_emb.npy   float16 [n_patients, 4096];  docs.parquet  patient_id, n_tokens
Batches are packed by token budget (sorted by length) so VRAM sits near the limit.

    python -m jepa.embed_text --rank 0 --world 4
"""

import argparse
import glob
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .paths import EMB

MODEL = "Qwen/Qwen3-Embedding-8B"
MAX_LEN = 8192


def load_patients(src_tag):
    rows = []
    for f in sorted(glob.glob(str(EMB / src_tag / "*" / "rank*" / "part*.patients.jsonl"))):
        rows.extend(json.loads(line) for line in open(f))
    seen, out = set(), []
    for r in rows:  # a patient appears once per store split; keep the first
        if r["patient_id"] not in seen:
            seen.add(r["patient_id"])
            out.append(r)
    return out


def chunk_ids(tok, text, window):
    """Token windows of <= window tokens (no overlap), each closed with EOS like a normal Qwen3-Embedding input."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    eos = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    return [ids[s:s + window] + [eos] for s in range(0, max(len(ids), 1), window)] if ids else []


@torch.inference_mode()
def embed(model, tok, texts, device, token_budget, pre_tokenized=False):
    enc = texts if pre_tokenized else tok(texts, add_special_tokens=True, truncation=True, max_length=MAX_LEN)["input_ids"]
    order = np.argsort([-len(e) for e in enc])
    out = [None] * len(texts)
    i = 0
    while i < len(order):
        L = len(enc[order[i]])
        n = max(1, token_budget // max(L, 1))
        idx = order[i:i + n]
        batch = tok.pad({"input_ids": [enc[j] for j in idx]}, padding=True, return_tensors="pt", padding_side="left")
        batch = {k: v.to(device) for k, v in batch.items()}
        h = model(**batch).last_hidden_state[:, -1]  # left padding -> last position is the last real token
        h = F.normalize(h.float(), dim=-1).half().cpu().numpy()
        for j, row in zip(idx, h):
            out[j] = row
        i += n
    return np.stack(out), [len(e) for e in enc]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--src", default="wsi")
    ap.add_argument("--token-budget", type=int, default=262144, help="padded tokens per forward batch (393216 OOMs on 80 GB)")
    ap.add_argument("--window", type=int, default=256, help="tokens per text chunk (one JEPA text token each)")
    a = ap.parse_args()
    device = torch.device("cuda", a.rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    pats = load_patients(a.src)[a.rank::a.world]
    print(f"[text r{a.rank}] {len(pats)} patients", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()

    rec_ids, rec_rows, doc_text = [], [], []
    for p in pats:
        recs = [r for r in p["ehr"] if r["text"].strip()]
        for k, r in enumerate(recs):
            for c, ids in enumerate(chunk_ids(tok, r["text"], a.window)):
                rec_ids.append(ids)
                rec_rows.append({"patient_id": p["patient_id"], "rec_idx": k, "chunk": c, "kind": r["kind"], "day": r["day"]})
        doc_text.append("\n".join(r["text"] for r in recs))
    t0 = time.time()
    rec_emb, rec_len = embed(model, tok, rec_ids, device, a.token_budget, pre_tokenized=True)
    print(f"[text r{a.rank}] {len(rec_ids)} chunks in {time.time() - t0:.0f}s; "
          f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB", flush=True)
    doc_emb, doc_len = embed(model, tok, doc_text, device, a.token_budget)
    print(f"[text r{a.rank}] {len(doc_text)} docs done in {time.time() - t0:.0f}s; "
          f"peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB", flush=True)

    out = EMB / "text"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"rank{a.rank}.rec_emb.npy", rec_emb)
    pd.DataFrame([r | {"n_tokens": n} for r, n in zip(rec_rows, rec_len)]).to_parquet(out / f"rank{a.rank}.records.parquet")
    np.save(out / f"rank{a.rank}.doc_emb.npy", doc_emb)
    pd.DataFrame({"patient_id": [p["patient_id"] for p in pats], "n_tokens": doc_len}).to_parquet(out / f"rank{a.rank}.docs.parquet")


if __name__ == "__main__":
    main()
