"""Pass 1 (GPU): H-optimus-0 tile embeddings + decoded text + OS labels for every TCGA patient.

One process per GPU (launch with scripts/embed_wsi_all.sh); rank r handles store items i with i % world == r,
for both store splits. Tiles from consecutive patients are pooled into one large forward batch, and the batch
size is auto-sized so peak VRAM is ~95% of the card (`--bs 0`, default).

Outputs (EMB/<tag>/<split>/rank<r>/part<p>.*):
    emb.npy        float16 [n_tiles, 1536]   H-optimus-0 CLS embedding per tile (final layer)
    tiles.parquet  patient_id, asset_id, row_index, days_offset, info0..7 (one row per tile, emb order)
    patients.jsonl patient_id, split, index, tile_start, tile_count, ehr, genomics, landmark, os_*
Resumable: a part is written atomically (patients.jsonl last); finished patients are skipped.
"""

import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader

from .paths import EMB
from .store import PatientTiles, store_len

MEAN = (0.707223, 0.578729, 0.703617)  # H-optimus-0 model card
STD = (0.211883, 0.230117, 0.177517)
DIM = 1536
META = ("patient_id", "split", "index", "ehr", "genomics", "landmark", "os_time", "os_event", "os_valid")


def load_hoptimus(device):
    model = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5, dynamic_img_size=False)
    return model.eval().to(device)


class Embedder:
    def __init__(self, model, device):
        self.model, self.device = model, device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, tiles_u8):
        x = tiles_u8.to(self.device, non_blocking=True).float().div_(255).sub_(self.mean).div_(self.std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(x).float().half()


def autosize_bs(embed, device, target=0.95):
    """Largest batch whose peak memory stays under `target` x card memory (doubling, then linear refine)."""
    total = torch.cuda.get_device_properties(device).total_memory

    def peak(bs):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            embed(torch.randint(0, 255, (bs, 3, 224, 224), dtype=torch.uint8))
            torch.cuda.synchronize(device)
            return torch.cuda.max_memory_allocated(device) / total
        except torch.OutOfMemoryError:
            return 2.0

    bs, best = 256, 0
    while (f := peak(bs)) <= target:
        best, bs = bs, bs * 2
    lo, hi = best, bs  # refine between the last fit and the first overshoot
    for _ in range(4):
        mid = (lo + hi) // 2 // 64 * 64
        if mid <= lo:
            break
        if peak(mid) <= target:
            lo = mid
        else:
            hi = mid
    torch.cuda.empty_cache()
    print(f"[autosize] bs={lo} peak={peak(lo):.3f} of {total / 2**30:.0f} GiB", flush=True)
    return lo


def done_indices(outdir):
    seen = set()
    for f in outdir.glob("part*.patients.jsonl"):
        seen.update(json.loads(line)["index"] for line in open(f))
    return seen


def write_part(outdir, p, embs, tile_rows, patients):
    tmp = f".tmp{os.getpid()}"
    np.save(outdir / f"part{p:04d}.emb{tmp}.npy", np.concatenate(embs) if embs else np.zeros((0, DIM), np.float16))
    pd.DataFrame(tile_rows).to_parquet(outdir / f"part{p:04d}.tiles{tmp}.parquet")
    with open(outdir / f"part{p:04d}.patients{tmp}.jsonl", "w") as f:
        for r in patients:
            f.write(json.dumps(r) + "\n")
    for kind, ext in (("emb", "npy"), ("tiles", "parquet"), ("patients", "jsonl")):  # patients last = commit
        os.replace(outdir / f"part{p:04d}.{kind}{tmp}.{ext}", outdir / f"part{p:04d}.{kind}.{ext}")


def tile_rows_of(it):
    info = it["image_info"].numpy()
    return [{"patient_id": it["patient_id"], "asset_id": int(it["asset_id"][t]), "row_index": int(it["row_index"][t]),
             "days_offset": int(it["days_offset"][t]), **{f"info{c}": float(info[t, c]) for c in range(info.shape[1])}}
            for t in range(info.shape[0])]


def run(split, rank, world, bs, workers, part_size, tag, embed):
    outdir = EMB / tag / split / f"rank{rank}"
    outdir.mkdir(parents=True, exist_ok=True)
    n = store_len(split)
    todo = [i for i in range(rank, n, world) if i not in done_indices(outdir)]
    p = len(list(outdir.glob("part*.patients.jsonl")))
    print(f"[{split} r{rank}] {len(todo)} patients to do, bs={bs}", flush=True)
    if not todo:
        return
    loader = DataLoader(PatientTiles(split, todo), batch_size=None, num_workers=workers, prefetch_factor=8,
                        pin_memory=True)
    pending = []                     # patients whose tiles are not yet embedded: (item, n_tiles)
    buf, buf_n = [], 0               # tile tensors waiting for a forward pass
    part_embs, part_tiles, part_pats, start = [], [], [], 0
    t0, ntiles, npat = time.time(), 0, 0

    def flush_forward(final=False):
        nonlocal buf, buf_n, pending, part_embs, part_tiles, part_pats, start, p, ntiles, npat
        if buf_n == 0 and not pending:
            return
        x = torch.cat(buf) if buf else torch.zeros(0, 3, 224, 224, dtype=torch.uint8)
        e = torch.cat([embed(x[s:s + bs]) for s in range(0, x.shape[0], bs)]).cpu().numpy() if buf_n else np.zeros((0, DIM), np.float16)
        off = 0
        for it, m in pending:
            part_embs.append(e[off:off + m])
            part_tiles.extend(tile_rows_of(it))
            part_pats.append({k: it[k] for k in META} | {"tile_start": start, "tile_count": m})
            off, start, ntiles, npat = off + m, start + m, ntiles + m, npat + 1
            if len(part_pats) == part_size:
                write_part(outdir, p, part_embs, part_tiles, part_pats)
                p, part_embs, part_tiles, part_pats, start = p + 1, [], [], [], 0
        buf, buf_n, pending = [], 0, []
        if final and part_pats:
            write_part(outdir, p, part_embs, part_tiles, part_pats)
            p, part_embs, part_tiles, part_pats, start = p + 1, [], [], [], 0
        dt = time.time() - t0
        print(f"[{split} r{rank}] {npat}/{len(todo)} patients, {ntiles} tiles, {ntiles / dt:.0f} tiles/s", flush=True)

    for it in loader:
        m = int(it["tiles"].shape[0])
        pending.append(({k: v for k, v in it.items() if k != "tiles"}, m))
        if m:
            buf.append(it["tiles"])
            buf_n += m
        if buf_n >= bs:
            flush_forward()
    flush_forward(final=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--bs", type=int, default=0, help="0 = auto-size to --vram of the card")
    ap.add_argument("--vram", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--part-size", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N items of each split")
    ap.add_argument("--tag", default="wsi", help="output subfolder of EMB (use wsi_smoke for tests)")
    a = ap.parse_args()
    device = torch.device("cuda", a.rank % torch.cuda.device_count())
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    embed = Embedder(load_hoptimus(device), device)
    bs = a.bs or autosize_bs(embed, device, a.vram)
    global store_len
    if a.limit:
        _len = store_len
        store_len = lambda s: min(_len(s), a.limit)  # noqa: E731
    for split in a.splits.split(","):
        run(split, a.rank, a.world, bs, a.workers, a.part_size, a.tag, embed)


if __name__ == "__main__":
    main()
