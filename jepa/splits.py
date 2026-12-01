"""Benchmark folds (PIBD 2024, ICFNet 2025) and the fold-matched SSL pools.

Each benchmark ships splits/5foldcv/tcga_<cancer>/splits_<k>.csv with columns train,val (val = the held-out
test fold). We keep them verbatim. For fold index k:

    TEST_k  = PIBD fold-k val  ∪  ICFNet fold-k val           (all 10 cohorts, ~1/5 of each)
    SSL_k   = every TCGA patient in the store (both store splits, all 33 projects)  \\  TEST_k

One JEPA model is pretrained per k on SSL_k (5 models total, shared by both benchmarks), so no test patient
of either benchmark's fold k is ever seen during pretraining, and the linear probe for (benchmark, cancer, k)
is fit on that benchmark's own fold-k train list only.

    python -m jepa.splits     # writes EMB/splits/{folds.parquet, ssl_pools.parquet, coverage.json}
"""

import json

import pandas as pd

from .paths import EMB, SPLITS

BENCH = {
    "PIBD": ["blca", "brca", "coadread", "hnsc", "stad"],
    "ICFNet": ["blca", "brca", "gbmlgg", "luad", "ucec"],
}
K = 5


def norm(pid):
    return str(pid).strip().upper()[:12]


def load_folds():
    """Long table: bench, cancer, fold, role (train|test), patient_id (12-char barcode)."""
    rows = []
    for bench, cancers in BENCH.items():
        for c in cancers:
            for k in range(K):
                df = pd.read_csv(SPLITS / bench / "splits" / "5foldcv" / f"tcga_{c}" / f"splits_{k}.csv", index_col=0)
                for col, role in (("train", "train"), ("val", "test")):
                    for pid in df[col].dropna():
                        rows.append({"bench": bench, "cancer": c, "fold": k, "role": role, "patient_id": norm(pid)})
    return pd.DataFrame(rows).drop_duplicates()


def store_patients():
    """patient_id -> store split, from the embedding pass's patients.jsonl (falls back to the store index)."""
    from glob import glob
    out = {}
    for f in glob(str(EMB / "wsi" / "*" / "rank*" / "part*.patients.jsonl")):
        for line in open(f):
            r = json.loads(line)
            out[norm(r["patient_id"])] = {"store_split": r["split"], "n_tiles": r["tile_count"],
                                          "n_ehr": len(r["ehr"]), "os_valid": r["os_valid"]}
    return pd.DataFrame.from_dict(out, orient="index").rename_axis("patient_id").reset_index()


def check_folds(folds):
    """Within each (bench, cancer, fold): train ∩ test = ∅; across folds the tests partition the cohort."""
    problems = []
    for (b, c), g in folds.groupby(["bench", "cancer"]):
        tests = [set(g[(g.fold == k) & (g.role == "test")].patient_id) for k in range(K)]
        for k in range(K):
            tr = set(g[(g.fold == k) & (g.role == "train")].patient_id)
            if tr & tests[k]:
                problems.append(f"{b}/{c} fold{k}: {len(tr & tests[k])} train∩test")
        for i in range(K):
            for j in range(i + 1, K):
                if tests[i] & tests[j]:
                    problems.append(f"{b}/{c}: test folds {i},{j} overlap by {len(tests[i] & tests[j])}")
    return problems


def main():
    out = EMB / "splits"
    out.mkdir(parents=True, exist_ok=True)
    folds = load_folds()
    store = store_patients()
    probs = check_folds(folds)
    in_store = set(store.patient_id)
    folds["in_store"] = folds.patient_id.isin(in_store)
    pools = []
    for k in range(K):
        test_k = set(folds[(folds.fold == k) & (folds.role == "test")].patient_id)
        for pid in store.patient_id:
            pools.append({"fold": k, "patient_id": pid, "in_ssl": pid not in test_k})
    pools = pd.DataFrame(pools)
    cov = {
        "fold_checks": probs or "ok",
        "store_patients": len(store),
        "per_cohort": {
            f"{b}/{c}": {"cohort": int(g.patient_id.nunique()),
                         "in_store": int(g[g.in_store].patient_id.nunique()),
                         "with_tiles": int(g.merge(store, on="patient_id").query("n_tiles > 0").patient_id.nunique()),
                         "with_text": int(g.merge(store, on="patient_id").query("n_ehr > 0").patient_id.nunique())}
            for (b, c), g in folds.groupby(["bench", "cancer"])},
        "ssl_pool_size": {int(k): int(g.in_ssl.sum()) for k, g in pools.groupby("fold")},
    }
    folds.to_parquet(out / "folds.parquet")
    pools.to_parquet(out / "ssl_pools.parquet")
    json.dump(cov, open(out / "coverage.json", "w"), indent=1)
    print(json.dumps(cov, indent=1))


if __name__ == "__main__":
    main()
