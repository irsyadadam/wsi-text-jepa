"""Linear Cox probe on frozen features, benchmark protocol (PIBD / ICFNet 5-fold CV, C-index on the test fold).

Labels: each benchmark's own survival_months / censorship (event = 1 - censorship), per case_id.
For (bench, cancer, fold k):  features from the fold-k JEPA (pretrained without TEST_k)  ->  standardise on
fold-k train  ->  ridge Cox (alpha by inner 5-fold CV C-index on fold-k train only)  ->  C-index on fold-k test.

Feature sets (all on identical patients):
    raw_wsi   mean H-optimus-0 tile embedding                          (1536)
    raw_txt   Qwen3-Embedding-8B whole-document embedding               (4096)
    raw_cat   [raw_wsi, raw_txt]
    jepa      [z_wsi, z_txt] from the fold-k JEPA context encoder       (2d)
    jepa_wsi / jepa_txt   each half alone

    python -m jepa.probe --tag jepa --gpu 0
"""

import argparse
import json
import warnings

import numpy as np
import pandas as pd
import torch
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from .model import JEPA
from .paths import EMB, RUNS, SPLITS
from .splits import BENCH, K, norm
from .train import Packed, make_batch, to

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def labels(bench, cancer):
    if bench == "PIBD":
        df = pd.read_csv(SPLITS / "PIBD" / "datasets_csv" / "metadata" / f"tcga_{cancer}.csv")
    else:
        df = pd.read_csv(SPLITS / "ICFNet" / "datasets_csv_sig" / "labels" / f"tcga_{cancer}_all_clean.csv",
                         usecols=lambda c: not c.endswith(("_rnaseq", "_cnv", "_mut")))
    df = df.groupby("case_id").first().reset_index()
    return pd.DataFrame({"patient_id": df.case_id.map(norm), "time": df.survival_months.astype(float),
                         "event": (1 - df.censorship).astype(bool)}).set_index("patient_id")


def y_of(lab):
    return np.array(list(zip(lab.event.values, lab.time.values)), dtype=[("event", bool), ("time", float)])


def cindex(model, X, lab):
    return concordance_index_censored(lab.event.values, lab.time.values, model.predict(X))[0]


N_PC = 256  # PCA width, fit on fold-k train only; same for every feature set (Newton-Cox on 5,632 dims is too slow)


def fit_cox(Xtr, ltr, seed=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z0 = (Xtr - mu) / sd
    k = min(N_PC, Z0.shape[0] - 1, Z0.shape[1])
    _, _, Vt = np.linalg.svd(Z0, full_matrices=False)
    W = Vt[:k].T
    Z = Z0 @ W
    zsd = Z.std(0) + 1e-6
    Z = Z / zsd
    proj = lambda X: ((X - mu) / sd) @ W / zsd  # noqa: E731
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    scores = {a: [] for a in ALPHAS}
    for itr, iva in skf.split(Z, ltr.event.values):
        for a in ALPHAS:
            try:
                m = CoxPHSurvivalAnalysis(alpha=a, ties="breslow", n_iter=200).fit(Z[itr], y_of(ltr.iloc[itr]))
                scores[a].append(cindex(m, Z[iva], ltr.iloc[iva]))
            except Exception:
                scores[a].append(np.nan)
    best = max(ALPHAS, key=lambda a: np.nanmean(scores[a]) if not np.all(np.isnan(scores[a])) else -1)
    m = CoxPHSurvivalAnalysis(alpha=best, ties="breslow", n_iter=200).fit(Z, y_of(ltr))
    return (lambda X: m.predict(proj(X))), best


def one(key, Xtr, Xte, ltr, lte):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(2):
        pred, alpha = fit_cox(Xtr, ltr, seed=key["fold"])
        ci = concordance_index_censored(lte.event.values, lte.time.values, pred(Xte))[0]
    return key | {"cindex": ci, "alpha": alpha, "n_train": len(ltr), "n_test": len(lte),
                  "n_test_events": int(lte.event.sum())}


@torch.no_grad()
def jepa_features(P, rows, ckpt, dev, bs=64, max_tiles=4096):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = sd["args"]
    model = JEPA(d=a["d"], depth=a["depth"]).to(dev).eval()
    model.load_state_dict(sd["model"])
    out = []
    for s in range(0, len(rows), bs):
        b = to(make_batch(P, rows[s:s + bs], max_tiles, 4096, None, train=False), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.readout(b).float().cpu())
    return torch.cat(out).numpy()


def raw_features(P, rows):
    w = np.stack([P.wsi(i)[0].float().mean(0).numpy() if P.wsi_ptr[i + 1] > P.wsi_ptr[i] else np.zeros(1536, np.float32)
                  for i in rows])
    t = P.doc_emb[rows].float().numpy()
    return {"raw_wsi": w, "raw_txt": t, "raw_cat": np.concatenate([w, t], 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="jepa")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--raw-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    dev = torch.device("cuda", a.gpu)
    P = Packed()
    folds = pd.read_parquet(EMB / "splits" / "folds.parquet")
    results = []
    for k in [int(x) for x in a.folds.split(",")]:
        fk = folds[folds.fold == k]
        need = sorted({p for p in fk.patient_id if p in P.index})
        rows = [P.index[p] for p in need]
        feats = raw_features(P, rows)
        ck = RUNS / f"{a.tag}_fold{k}" / "last.pt"
        if not a.raw_only and ck.exists():
            z = jepa_features(P, rows, ck, dev)
            d = z.shape[1] // 2
            feats |= {"jepa": z, "jepa_wsi": z[:, :d], "jepa_txt": z[:, d:],
                      "raw_cat+jepa": np.concatenate([feats["raw_cat"], z], 1)}  # does JEPA add to raw?
        pos = {p: j for j, p in enumerate(need)}
        jobs = []
        for bench, cancers in BENCH.items():
            for c in cancers:
                lab = labels(bench, c)
                g = fk[(fk.bench == bench) & (fk.cancer == c)]
                tr = [p for p in g[g.role == "train"].patient_id if p in pos and p in lab.index]
                te = [p for p in g[g.role == "test"].patient_id if p in pos and p in lab.index]
                for name, F in feats.items():
                    jobs.append(({"bench": bench, "cancer": c, "fold": k, "features": name},
                                 F[[pos[p] for p in tr]], F[[pos[p] for p in te]], lab.loc[tr], lab.loc[te]))
        for r in Parallel(n_jobs=a.jobs)(delayed(one)(*j) for j in jobs):
            results.append(r)
            print(json.dumps(r), flush=True)
    res = pd.DataFrame(results)
    out = RUNS / f"probe_{a.tag}{'_raw' if a.raw_only else ''}{a.out_suffix}"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "per_fold.csv", index=False)
    summ = res.groupby(["bench", "features", "cancer"]).cindex.agg(["mean", "std"]).round(4)
    summ.to_csv(out / "summary.csv")
    table = res.groupby(["bench", "features", "cancer"]).cindex.mean().unstack("cancer").round(3)
    table["AVG"] = table.mean(1).round(3)
    table.to_csv(out / "table.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
