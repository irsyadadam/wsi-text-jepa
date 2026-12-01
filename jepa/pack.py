"""Pack frozen-encoder outputs into one per-patient token table (RAM-sized, ~6 GB).

    WSI tokens : H-optimus-0 tile CLS [1536] + tile (x, y) in tile units, centred per slide + slide index
    Text tokens: Qwen3-Embedding-8B chunk embedding [4096] + record index

Output EMB/packed.pt = dict(
    patient_id  list[str] (12-char barcode),  store_split list[str],  os_time/os_event/os_valid tensors,
    wsi_emb fp16 [T,1536], wsi_xy fp32 [T,2], wsi_slide int16 [T], wsi_ptr int64 [P+1],
    txt_emb fp16 [C,4096], txt_rec int16 [C],  txt_ptr int64 [P+1],
    doc_emb fp16 [P,4096]  (whole-document embedding, probe baseline), has_doc bool [P])

    python -m jepa.pack
"""

import glob
import json

import numpy as np
import pandas as pd
import torch

from .paths import EMB


def load_wsi():
    pats, embs, tiles = [], [], []
    for f in sorted(glob.glob(str(EMB / "wsi" / "*" / "rank*" / "part*.patients.jsonl"))):
        stem = f[: -len(".patients.jsonl")]
        e = np.load(stem + ".emb.npy", mmap_mode="r")
        t = pd.read_parquet(stem + ".tiles.parquet")
        for line in open(f):
            r = json.loads(line)
            s, n = r["tile_start"], r["tile_count"]
            pats.append(r)
            embs.append(np.asarray(e[s:s + n]))
            tiles.append(t.iloc[s:s + n])
    return pats, embs, tiles


def slide_coords(t):
    """(x, y) in tile units, centred per slide; slide index 0..S-1 per patient (by first appearance)."""
    if len(t) == 0:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.int16)
    sid = pd.factorize(t["asset_id"].values)[0].astype(np.int16)
    xy = t[["info0", "info1"]].values.astype(np.float64) / 224.0
    for s in np.unique(sid):
        m = sid == s
        xy[m] -= xy[m].mean(0, keepdims=True)
    return xy.astype(np.float32), sid


def main():
    pats, embs, tiles = load_wsi()
    order = {}
    for i, r in enumerate(pats):
        order.setdefault(r["patient_id"][:12].upper(), i)  # one row per patient
    keep = sorted(order.values())
    pid = [pats[i]["patient_id"][:12].upper() for i in keep]

    rec = pd.concat([pd.read_parquet(f).assign(_f=f) for f in sorted(glob.glob(str(EMB / "text" / "rank*.records.parquet")))])
    rec_emb = np.concatenate([np.load(f) for f in sorted(glob.glob(str(EMB / "text" / "rank*.rec_emb.npy")))])
    docs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(EMB / "text" / "rank*.docs.parquet")))])
    doc_emb = np.concatenate([np.load(f) for f in sorted(glob.glob(str(EMB / "text" / "rank*.doc_emb.npy")))])
    assert len(rec) == len(rec_emb) and len(docs) == len(doc_emb)
    rec["row"] = np.arange(len(rec))
    rec["pid"] = rec.patient_id.str[:12].str.upper()
    by_pid = {k: g.sort_values(["rec_idx", "chunk"]).row.values for k, g in rec.groupby("pid")}
    doc_row = {p[:12].upper(): i for i, p in enumerate(docs.patient_id)}

    w_emb, w_xy, w_sl, w_ptr, t_emb, t_rec, t_ptr = [], [], [], [0], [], [], [0]
    d_emb, has_doc = np.zeros((len(pid), doc_emb.shape[1]), np.float16), np.zeros(len(pid), bool)
    for j, i in enumerate(keep):
        xy, sl = slide_coords(tiles[i])
        w_emb.append(embs[i]); w_xy.append(xy); w_sl.append(sl); w_ptr.append(w_ptr[-1] + len(xy))
        rows = by_pid.get(pid[j], np.zeros(0, int))
        t_emb.append(rec_emb[rows]); t_rec.append(rec.rec_idx.values[rows].astype(np.int16)); t_ptr.append(t_ptr[-1] + len(rows))
        if pid[j] in doc_row:
            d_emb[j], has_doc[j] = doc_emb[doc_row[pid[j]]], True
    out = {
        "patient_id": pid,
        "store_split": [pats[i]["split"] for i in keep],
        "os_time": torch.tensor([pats[i]["os_time"] for i in keep]),
        "os_event": torch.tensor([pats[i]["os_event"] for i in keep]),
        "os_valid": torch.tensor([pats[i]["os_valid"] for i in keep]),
        "wsi_emb": torch.from_numpy(np.concatenate(w_emb)), "wsi_xy": torch.from_numpy(np.concatenate(w_xy)),
        "wsi_slide": torch.from_numpy(np.concatenate(w_sl)), "wsi_ptr": torch.tensor(w_ptr),
        "txt_emb": torch.from_numpy(np.concatenate(t_emb)), "txt_rec": torch.from_numpy(np.concatenate(t_rec)),
        "txt_ptr": torch.tensor(t_ptr),
        "doc_emb": torch.from_numpy(d_emb), "has_doc": torch.from_numpy(has_doc),
    }
    torch.save(out, EMB / "packed.pt")
    nw, nt = np.diff(w_ptr), np.diff(t_ptr)
    print(f"patients {len(pid)} | tiles {w_ptr[-1]} (per patient median {np.median(nw):.0f}, max {nw.max()}, zero {np.sum(nw == 0)})"
          f" | text chunks {t_ptr[-1]} (median {np.median(nt):.0f}, max {nt.max()}, zero {np.sum(nt == 0)})"
          f" | both {np.sum((nw > 0) & (nt > 0))}")


if __name__ == "__main__":
    main()
