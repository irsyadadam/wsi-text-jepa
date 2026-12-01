"""Pretrain one JEPA per benchmark fold index k on SSL_k (all TCGA patients minus TEST_k). No labels are used.

Masking (per patient, per step):
    W->T  (p=0.3)  context = all sampled WSI tiles;          targets = ALL text tokens
    T->W  (p=0.3)  context = all text tokens;                targets = 25% of sampled WSI tiles (random)
    joint (p=0.4)  WSI: 4 spatial blocks hide ~50% of tiles; text: 50% of chunks hidden; context = the rest
A patient with one modality always gets `joint` on that modality.
WSI tiles are subsampled to --max-tiles per step (augmentation + bounded cost); text is capped at --max-text.

    python -m jepa.train --fold 0 --gpu 0
"""

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from .model import JEPA
from .paths import EMB, RUNS


class Packed:
    def __init__(self, path=EMB / "packed.pt"):
        self.__dict__.update(torch.load(path, weights_only=False))
        self.index = {p: i for i, p in enumerate(self.patient_id)}

    def wsi(self, i):
        s, e = int(self.wsi_ptr[i]), int(self.wsi_ptr[i + 1])
        return self.wsi_emb[s:e], self.wsi_xy[s:e], self.wsi_slide[s:e]

    def txt(self, i):
        s, e = int(self.txt_ptr[i]), int(self.txt_ptr[i + 1])
        return self.txt_emb[s:e], self.txt_rec[s:e]


def block_mask(xy, frac=0.5, n_blocks=4, rng=None):
    """Hide ~frac of tiles as n_blocks spatially contiguous blocks (nearest tiles to random centres)."""
    n = xy.shape[0]
    hide = torch.zeros(n, dtype=torch.bool)
    per = max(1, int(round(frac * n / n_blocks)))
    for _ in range(n_blocks):
        c = xy[rng.integers(n)]
        d = ((xy - c) ** 2).sum(-1)
        hide[torch.topk(-d, min(per, n)).indices] = True
    return hide


def make_batch(P, idx, max_tiles, max_text, rng, train=True):
    """Pad a batch of patients; masks: valid / ctx / tgt over [Nw | Nt]."""
    items = []
    for i in idx:
        we, wxy, wsl = P.wsi(i)
        te, tr = P.txt(i)
        if we.shape[0] > max_tiles:
            sel = torch.from_numpy(rng.choice(we.shape[0], max_tiles, replace=False)) if train else torch.arange(max_tiles)
            we, wxy, wsl = we[sel], wxy[sel], wsl[sel]
        te, tr = te[:max_text], tr[:max_text]
        nw, nt = we.shape[0], te.shape[0]
        cw, tw = torch.ones(nw, dtype=torch.bool), torch.zeros(nw, dtype=torch.bool)
        ct, tt = torch.ones(nt, dtype=torch.bool), torch.zeros(nt, dtype=torch.bool)
        if train:
            mode = rng.choice(["w2t", "t2w", "joint"], p=[0.3, 0.3, 0.4]) if (nw and nt) else "joint"
            if mode == "w2t":
                ct[:], tt[:] = False, True
            elif mode == "t2w":
                cw[:] = False
                tw[torch.from_numpy(rng.random(nw) < 0.25)] = True
                if not tw.any():
                    tw[rng.integers(nw)] = True
            else:
                if nw >= 2:
                    hide = block_mask(wxy, 0.5, 4, rng)
                    cw &= ~hide; tw |= hide
                if nt >= 2:
                    hide = torch.from_numpy(rng.random(nt) < 0.5)
                    if hide.all():
                        hide[rng.integers(nt)] = False
                    ct &= ~hide; tt |= hide
                if not (tw.any() or tt.any()):  # single-token patient: nothing to predict -> mask nothing, no loss
                    pass
        items.append((we, wxy, wsl, te, tr, cw, tw, ct, tt))
    Nw = max(1, max(it[0].shape[0] for it in items))
    Nt = max(1, max(it[3].shape[0] for it in items))
    B = len(items)
    b = {"w_emb": torch.zeros(B, Nw, 1536, dtype=torch.float16), "w_xy": torch.zeros(B, Nw, 2),
         "w_slide": torch.zeros(B, Nw, dtype=torch.long), "t_emb": torch.zeros(B, Nt, 4096, dtype=torch.float16),
         "t_rec": torch.zeros(B, Nt, dtype=torch.long)}
    valid, ctx, tgt = (torch.zeros(B, Nw + Nt, dtype=torch.bool) for _ in range(3))
    for k, (we, wxy, wsl, te, tr, cw, tw, ct, tt) in enumerate(items):
        nw, nt = we.shape[0], te.shape[0]
        b["w_emb"][k, :nw], b["w_xy"][k, :nw], b["w_slide"][k, :nw] = we, wxy, wsl.long()
        b["t_emb"][k, :nt], b["t_rec"][k, :nt] = te, tr.long()
        valid[k, :nw], valid[k, Nw:Nw + nt] = True, True
        ctx[k, :nw], ctx[k, Nw:Nw + nt] = cw, ct
        tgt[k, :nw], tgt[k, Nw:Nw + nt] = tw, tt
    empty = ~ctx.any(1)  # guard: attention over zero keys -> NaN; give such rows one dummy context token
    ctx[empty, 0] = True
    b.update(valid=valid, ctx=ctx & valid | (ctx & empty[:, None]), tgt=tgt & valid)
    return b


class BatchStream(torch.utils.data.IterableDataset):
    """Builds padded, masked batches in DataLoader workers (CPU-heavy part off the training loop).
    Worker w builds batches w, w + W, ... of a fixed per-epoch patient order, with its own RNG."""

    def __init__(self, P, order, bs, max_tiles, max_text, seed, train=True):
        self.P, self.order, self.bs, self.mt, self.mx, self.seed, self.train = P, order, bs, max_tiles, max_text, seed, train

    def __iter__(self):
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([*self.seed, wid])
        starts = list(range(0, len(self.order), self.bs))
        for j in range(wid, len(starts), nw):
            s = starts[j]
            yield j, make_batch(self.P, self.order[s:s + self.bs], self.mt, self.mx, rng, self.train)


def batches(P, order, bs, max_tiles, max_text, seed, workers, train=True):
    """Yield batches in order (re-sorted by index, since workers interleave)."""
    dl = torch.utils.data.DataLoader(BatchStream(P, order, bs, max_tiles, max_text, seed, train), batch_size=None,
                                     num_workers=workers, prefetch_factor=4, pin_memory=True)
    pending, nxt = {}, 0
    for j, b in dl:
        pending[j] = b
        while nxt in pending:
            yield pending.pop(nxt)
            nxt += 1


def to(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def cosine(step, total, warm, base, final=0.0):
    if step < warm:
        return base * step / max(1, warm)
    t = (step - warm) / max(1, total - warm)
    return final + (base - final) * 0.5 * (1 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    ap.add_argument("--max-tiles", type=int, default=256)
    ap.add_argument("--max-text", type=int, default=64)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="jepa")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed + a.fold)
    dev = torch.device("cuda", a.gpu)
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = True

    P = Packed()
    pools = pd.read_parquet(EMB / "splits" / "ssl_pools.parquet")
    pool = [P.index[p] for p in pools[(pools.fold == a.fold) & pools.in_ssl].patient_id if p in P.index]
    pool = [i for i in pool if int(P.wsi_ptr[i + 1] - P.wsi_ptr[i]) + int(P.txt_ptr[i + 1] - P.txt_ptr[i]) >= 2]
    perm = rng.permutation(pool)
    n_val = max(64, len(perm) // 20)                     # 5% of SSL_k held out for the SSL loss only (no labels)
    val, tr = perm[:n_val].tolist(), perm[n_val:].tolist()
    out = RUNS / f"{a.tag}_fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a) | {"n_train": len(tr), "n_val": len(val)}, open(out / "config.json", "w"), indent=1)

    model = JEPA(d=a.d, depth=a.depth).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    spe = math.ceil(len(tr) / a.bs)
    total, warm = a.epochs * spe, 10 * spe
    print(f"fold {a.fold}: train {len(tr)} val {len(val)} | {spe} steps/epoch, {total} steps | "
          f"params {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)
    log = open(out / "log.jsonl", "a")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(tr).tolist()
        agg = {}
        for b in batches(P, order, a.bs, a.max_tiles, a.max_text, (a.seed, a.fold, ep), a.workers):
            b = to(b, dev)
            for g in opt.param_groups:
                g["lr"] = cosine(step, total, warm, a.lr, a.lr * 0.01)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, st = model(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            m = a.ema[0] + (a.ema[1] - a.ema[0]) * step / total
            model.copy_to_target(m)
            step += 1
            for k, v in {"loss": loss.detach(), **st}.items():
                agg[k] = agg.get(k, 0.0) + float(v)
        tr_stats = {k: v / spe for k, v in agg.items()}
        model.eval()
        vagg, nb = {}, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # fixed seed -> same val masks each epoch
            for vb in batches(P, val, a.bs, a.max_tiles, a.max_text, (1234,), min(a.workers, 4)):
                loss, st = model(to(vb, dev))
                for k, v in {"loss": loss, **st}.items():
                    vagg[k] = vagg.get(k, 0.0) + float(v)
                nb += 1
        rec = {"epoch": ep, "step": step, "lr": opt.param_groups[0]["lr"], "ema": m, "sec": round(time.time() - t0),
               **{f"train_{k}": round(v, 5) for k, v in tr_stats.items()},
               **{f"val_{k}": round(v / nb, 5) for k, v in vagg.items()},
               "gpu_mem_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        if (ep + 1) % 25 == 0 or ep == a.epochs - 1:
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep}, out / "last.pt")
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
