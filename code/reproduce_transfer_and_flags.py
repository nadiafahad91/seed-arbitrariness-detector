"""Regenerate the transferred detector H_T, its top-20% flags and its paired comparisons
from the archived per-user files alone (no model checkpoints, CPU only).

Setting of Section 5.5 (reference seed 5, outcome seeds 42 and 1 to 4). For each backbone and each
held-out dataset, H_T is fitted on the other four datasets (within-dataset percentile ranks of the nine
inputs and of Dis@10, at most 50,000 users per source drawn with numpy seed 42) and scores half B of the
held-out dataset. Writes:
  results/per_user/per_user_B_<dataset>_<backbone>.tsv.gz : adds the column H_T (half B only)
  results/rev2_transfer_reproduced.tsv                    : Spearman, paired bootstrap and precision at 20%
Usage:  python reproduce_transfer_and_flags.py [--write-scores]
"""
import sys, os, numpy as np, pandas as pd, lightgbm as lgb
from scipy.stats import rankdata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DATASETS = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
BACKBONES = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
FEATS = CHEAP + ["MC5"]
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
CAP, BOOT, BUDGET, SEED = 50000, 1000, 0.20, 42

def pct(v): return (rankdata(v) - 0.5) / len(v)
def sp(x, y): return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
def flags(s, frac=BUDGET):
    k = int(round(frac * len(s))); f = np.zeros(len(s), bool); f[np.argsort(-s, kind="stable")[:k]] = True; return f
def prec(s, y): f, t = flags(s), flags(y); return float((f & t).sum() / max(f.sum(), 1))
def path(ds, bb): return os.path.join(ROOT, "per_user", f"per_user_B_{ds}_{bb}.tsv.gz")

def transfer(F, held):
    rng = np.random.default_rng(SEED); Xs, ys = [], []
    for ds in DATASETS:
        if ds == held: continue
        f = F[ds]; X = np.column_stack([pct(f[k].values) for k in FEATS]); y = pct(f["dis10_label"].values)
        idx = rng.choice(len(y), min(len(y), CAP), replace=False); Xs.append(X[idx]); ys.append(y[idx])
    T = F[held]; hB = T["half_B"].values.astype(bool)
    Xt = np.column_stack([pct(T[k].values) for k in FEATS])[hB]
    return lgb.LGBMRegressor(**LGB).fit(np.vstack(Xs), np.concatenate(ys)).predict(Xt)

rows = []
for bb in BACKBONES:
    F = {ds: pd.read_csv(path(ds, bb), sep="\t") for ds in DATASETS}
    for ds in DATASETS:
        T = F[ds]; hB = T["half_B"].values.astype(bool); y = T["dis10_label"].values[hB]
        ht = transfer(F, ds); mc5 = T["MC5"].values[hB]; m = len(y)
        rng = np.random.default_rng(SEED); d = []
        for _ in range(BOOT):
            i = rng.integers(0, m, m); ry = rankdata(y[i])
            d.append(np.corrcoef(rankdata(ht[i]), ry)[0, 1] - np.corrcoef(rankdata(mc5[i]), ry)[0, 1])
        rows.append({"dataset": ds, "backbone": bb, "n_half_B": m, "rho[HT]": sp(ht, y), "rho[MC5]": sp(mc5, y),
                     "diff[HT-MC5]": sp(ht, y) - sp(mc5, y), "lo[HT-MC5]": np.percentile(d, 2.5), "hi[HT-MC5]": np.percentile(d, 97.5),
                     "prec20[HT]": prec(ht, y), "prec20[MC5]": prec(mc5, y)})
        print(f"{bb:8s} {ds:26s} HT {rows[-1]['rho[HT]']:.4f}  MC5 {rows[-1]['rho[MC5]']:.4f}  prec20 HT {rows[-1]['prec20[HT]']:.3f}")
        if "--write-scores" in sys.argv:
            col = np.full(len(T), np.nan); col[hB] = ht; T["H_T"] = np.round(col, 6)
            T.to_csv(path(ds, bb), sep="\t", index=False, compression="gzip", float_format="%.6g")
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "rev2_transfer_reproduced.tsv"), sep="\t", index=False, float_format="%.4f")
