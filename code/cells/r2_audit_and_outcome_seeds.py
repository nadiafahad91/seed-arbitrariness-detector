# ==== IJIES second revision, Cell C (pre-registration 08, 13 Dec 2026): audit exports, boundary checks,
# ==== outcome-seed sensitivity. CPU runtime is enough. Standalone: paste into a fresh Colab session.
# Reads only the Drive folder pcr_rec_gate1b. Writes rev2_* files there. Resumable per pair.
import os, json, time, gc, itertools
import numpy as np, pandas as pd
from scipy.stats import rankdata
import lightgbm as lgb
from google.colab import drive
drive.mount('/content/drive')

OUT_DIR = "/content/drive/MyDrive/pcr_rec_gate1b"
SPLIT_SEED = 42
DATASETS = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
BEAUTY = "Beauty2014"
ITEMS = {"ML-1M": 3706, "Video_Games": 25612, "Musical_Instruments": 24587, "Industrial_and_Scientific": 25848,
         "Baby_Products": 36013, BEAUTY: 12101}
BBS = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
OLD_BB, OLD_SEEDS = ["SASRec", "GRU4Rec", "DAE"], [42, 1, 2, 3, 4]
REF, P2S, OUTS = 5, 6, [42, 1, 2, 3, 4]
POOL = [42, 1, 2, 3, 4, 7, 8, 9]                       # outcome seeds available besides REF and P2S
DISJ = {"set1": [42, 1, 2, 3], "set2": [4, 7, 8, 9]}
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
FEATS = CHEAP + ["MC5"]
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
CAP, BOOT = 50000, 1000

def P(prefix, name): return os.path.join(OUT_DIR, f"{prefix}_{name}")
def safe_call(fn, *a, tries=6, **kw):
    for k in range(tries):
        try: return fn(*a, **kw)
        except (OSError, ValueError, EOFError) as e:
            print(f"  Drive access failed ({type(e).__name__}), remounting, attempt {k + 1}/{tries}"); gc.collect(); time.sleep(10)
            try: drive.mount('/content/drive', force_remount=True)
            except Exception as e2: print("  remount error:", e2)
    raise RuntimeError("Drive access failed repeatedly")
def exists(p): return safe_call(os.path.exists, p)
def is_old(ds, bb, s): return ds != BEAUTY and bb in OLD_BB and s in OLD_SEEDS
def tier1(ds, bb, s):
    p = P("gate1b", f"tier1_{ds}_{bb}_seed{s}.pkl") if is_old(ds, bb, s) else P("gate3", f"tier1_{ds}_{bb}_seed{s}.pkl")
    return safe_call(pd.read_pickle, p).reset_index(drop=True)
def top50(ds, bb, s):
    p = P("alt1g2", f"top50_{ds}_{bb}_seed{s}.npz") if is_old(ds, bb, s) else P("gate3", f"top50_{ds}_{bb}_seed{s}.npz")
    def rd(q):
        with np.load(q) as z: return z["ids"].astype(np.int32).copy(), z["logit"].astype(np.float32).copy()
    return safe_call(rd, p)
def inter(a, b, chunk=20000):
    o = np.empty(len(a), np.int16)
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]; o[i:i + chunk] = (x[:, :, None] == y[:, None, :]).sum((1, 2))
    return o
def jac_from_inter(c): return c / (20.0 - c)
def sp(x, y):
    r = np.corrcoef(rankdata(x), rankdata(y))[0, 1]; return float(r) if np.isfinite(r) else np.nan
def pct(v): return (rankdata(v) - 0.5) / len(v)
def ci(v): v = np.asarray(v, float); return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
def boot_rho_diffs(pr, yb, comps, m):
    rng = np.random.default_rng(SPLIT_SEED); need = sorted({k for ab in comps.values() for k in ab}); out = {c: [] for c in comps}
    for _ in range(BOOT):
        i = rng.integers(0, m, m); ry = rankdata(yb[i]); rho = {k: np.corrcoef(rankdata(pr[k][i]), ry)[0, 1] for k in need}
        for c, (a, b) in comps.items(): out[c].append(rho[a] - rho[b])
    return {c: ci(v) for c, v in out.items()}
def seeds_of(ds): return [REF, P2S] + (OUTS if ds == BEAUTY else POOL)

# ================= 1. per-user overlaps (setting of Section 5.5) =================
print("=== 1. per-user overlaps ===")
for ds in DATASETS + [BEAUTY]:
    for bb in BBS:
        fp = P("rev2", f"overlap_{ds}_{bb}.tsv.gz")
        if exists(fp): continue
        t = {s: top50(ds, bb, s)[0][:, :10] for s in [REF, P2S] + OUTS}
        n = len(t[REF]); O = {"half_B": np.random.default_rng(SPLIT_SEED).random(n) >= 0.5}
        for a, b in itertools.combinations(OUTS, 2): O[f"shared_seed{a}_seed{b}"] = inter(t[a], t[b])
        O[f"shared_ref{REF}_p2{P2S}"] = inter(t[REF], t[P2S])
        safe_call(pd.DataFrame(O).to_csv, fp, sep="\t", index=False, compression="gzip")
        print(f"  {ds:26s} {bb:8s} users {n}")

# ================= 2. boundary checks =================
print("=== 2. ties, zero spread, eligible items ===")
fp = P("rev2", "boundary_checks.tsv")
if not exists(fp):
    rows = []
    for ds in DATASETS + [BEAUTY]:
        for bb in BBS:
            cf = tier1(ds, bb, REF); mh = int(cf["hist_len"].max()) if "hist_len" in cf.columns else -1
            for s in seeds_of(ds):
                ids, L = top50(ds, bb, s)
                rows.append({"dataset": ds, "backbone": bb, "seed": s, "users": len(L),
                             "ties_10_11": int((L[:, 9] == L[:, 10]).sum()), "ties_20_21": int((L[:, 19] == L[:, 20]).sum()),
                             "zero_spread_1_50": int(((L[:, 0] - L[:, 49]) <= 0).sum()),
                             "masked_in_top50": int((L <= -1e8).sum()),
                             "max_history": mh, "min_eligible": ITEMS[ds] - mh if mh >= 0 else -1})
    B = pd.DataFrame(rows); safe_call(B.to_csv, fp, sep="\t", index=False)
B = safe_call(pd.read_csv, fp, sep="\t")
print(B.groupby("dataset")[["users", "ties_10_11", "ties_20_21", "zero_spread_1_50", "masked_in_top50", "min_eligible"]]
      .agg({"users": "first", "ties_10_11": "sum", "ties_20_21": "sum", "zero_spread_1_50": "sum", "masked_in_top50": "sum", "min_eligible": "min"}))
print("models checked:", len(B), "| user-model cases:", int(B.users.sum()), "| ties at 10/11:", int(B.ties_10_11.sum()))

# ================= 3. outcome-seed sensitivity (pre-registration 08) =================
print("=== 3. outcome-seed sensitivity ===")
SUBSETS = [list(c) for c in itertools.combinations(POOL, 5)]
def _read_npz(p):
    with np.load(p) as z: return {k: z[k].copy() for k in z.files}
def base_features(ds, bb): return safe_call(_read_npz, P("rev", f"feat_B_{ds}_{bb}.npz"))
def pair_jacs(ds, bb):
    t = {s: top50(ds, bb, s)[0][:, :10] for s in POOL}
    return {(a, b): jac_from_inter(inter(t[a], t[b])) for a, b in itertools.combinations(POOL, 2)}
def label(J, seeds): return 1 - np.mean([J[(a, b) if (a, b) in J else (b, a)] for a, b in itertools.combinations(seeds, 2)], 0)

feat_cache, label_cache = {}, {}
for ds in DATASETS:
    for bb in BBS:
        fp = P("rev2", f"seedsens_{ds}_{bb}.tsv")
        if exists(fp) and exists(P("rev2", f"disjlabels_{ds}_{bb}.npz")): continue
        t0 = time.time(); F = base_features(ds, bb); J = pair_jacs(ds, bb)
        hB = F["half_B"].astype(bool); hA = ~hB
        X = np.column_stack([F[k] for k in FEATS]); Xc = np.column_stack([F[k] for k in CHEAP])
        rows = []
        for sub in SUBSETS:
            y = label(J, sub); yb = y[hB]
            h = lgb.LGBMRegressor(**LGB).fit(X[hA], y[hA]).predict(X[hB])
            l = lgb.LGBMRegressor(**LGB).fit(Xc[hA], y[hA]).predict(Xc[hB])
            rows.append({"dataset": ds, "backbone": bb, "subset": "-".join(map(str, sub)),
                         "rho[H]": sp(h, yb), "rho[L]": sp(l, yb), "rho[MC5]": sp(F["MC5"][hB], yb), "rho[P2]": sp(F["P2"][hB], yb)})
        safe_call(pd.DataFrame(rows).to_csv, fp, sep="\t", index=False)
        safe_call(np.savez, P("rev2", f"disjlabels_{ds}_{bb}.npz"), **{k: label(J, v) for k, v in DISJ.items()})
        print(f"  {ds:26s} {bb:8s} 56 subsets in {(time.time() - t0) / 60:.1f} min"); del J; gc.collect()

S = pd.concat([safe_call(pd.read_csv, P("rev2", f"seedsens_{ds}_{bb}.tsv"), sep="\t") for ds in DATASETS for bb in BBS])
for c in ["MC5", "L", "P2"]: S[f"diff[H-{c}]"] = S["rho[H]"] - S[f"rho[{c}]"]
G = S.groupby("subset").agg(**{f"med_diff[H-{c}]": (f"diff[H-{c}]", "median") for c in ["MC5", "L", "P2"]},
                            **{f"wins[H-{c}]": (f"diff[H-{c}]", lambda v: int((v > 0).sum())) for c in ["MC5", "L", "P2"]},
                            med_rho_H=("rho[H]", "median"))
safe_call(G.reset_index().to_csv, P("rev2", "seedsens_by_subset.tsv"), sep="\t", index=False)

# disjoint sets: bootstrap intervals and the transferred detector with the same outcome seeds
fp = P("rev2", "seedsens_disjoint.tsv")
if not exists(fp):
    rows = []
    for bb in BBS:
        allF = {}
        for ds in DATASETS:
            F = base_features(ds, bb)
            F.update(safe_call(_read_npz, P("rev2", f"disjlabels_{ds}_{bb}.npz")))
            allF[ds] = F
        for setname in DISJ:
            for held in DATASETS:
                rng = np.random.default_rng(SPLIT_SEED); Xs, ys = [], []
                for ds, F in allF.items():
                    if ds == held: continue
                    Xr = np.column_stack([pct(F[k]) for k in FEATS]); yr = pct(F[setname])
                    idx = rng.choice(len(yr), min(len(yr), CAP), replace=False); Xs.append(Xr[idx]); ys.append(yr[idx])
                T = allF[held]; hB = T["half_B"].astype(bool); hA = ~hB; y = T[setname]; yb = y[hB]; m = len(yb)
                X = np.column_stack([T[k] for k in FEATS]); Xc = np.column_stack([T[k] for k in CHEAP])
                pr = {"H": lgb.LGBMRegressor(**LGB).fit(X[hA], y[hA]).predict(X[hB]),
                      "L": lgb.LGBMRegressor(**LGB).fit(Xc[hA], y[hA]).predict(Xc[hB]),
                      "MC5": T["MC5"][hB], "P2": T["P2"][hB],
                      "HT": lgb.LGBMRegressor(**LGB).fit(np.vstack(Xs), np.concatenate(ys)).predict(
                          np.column_stack([pct(T[k]) for k in FEATS])[hB])}
                comps = {"H-MC5": ("H", "MC5"), "H-L": ("H", "L"), "H-P2": ("H", "P2"), "HT-MC5": ("HT", "MC5")}
                d = boot_rho_diffs(pr, yb, comps, m)
                row = {"set": setname, "dataset": held, "backbone": bb, **{f"rho[{k}]": sp(v, yb) for k, v in pr.items()}}
                for c, (lo, hi) in d.items():
                    a, b = comps[c]; row[f"diff[{c}]"] = row[f"rho[{a}]"] - row[f"rho[{b}]"]; row[f"lo[{c}]"], row[f"hi[{c}]"] = lo, hi
                rows.append(row); print(f"  {setname} {held:26s} {bb:8s} H {row['rho[H]']:.3f} HT {row['rho[HT]']:.3f} MC5 {row['rho[MC5]']:.3f}")
        del allF; gc.collect()
    safe_call(pd.DataFrame(rows).to_csv, fp, sep="\t", index=False)
Dj = safe_call(pd.read_csv, fp, sep="\t")

# ================= verdict =================
V = {"C1_min_wins_over_subsets": {c: int(G[f"wins[H-{c}]"].min()) for c in ["MC5", "L", "P2"]},
     "C1_pass": bool(all(G[f"wins[H-{c}]"].min() >= 18 for c in ["MC5", "L", "P2"])),
     "subset_median_gain_min_med_max": {c: [round(float(G[f"med_diff[H-{c}]"].min()), 4), round(float(G[f"med_diff[H-{c}]"].median()), 4),
                                           round(float(G[f"med_diff[H-{c}]"].max()), 4)] for c in ["MC5", "L", "P2"]},
     "subset_median_rho_H_min_max": [round(float(G.med_rho_H.min()), 4), round(float(G.med_rho_H.max()), 4)],
     "published_subset_check": G.loc["42-1-2-3-4", ["med_rho_H"]].round(4).to_dict() if "42-1-2-3-4" in G.index else None}
for sname, x in Dj.groupby("set"):
    V[f"C2_{sname}"] = {c: {"wins": int((x[f"diff[H-{c}]"] > 0).sum()), "ci_above_0": int((x[f"lo[H-{c}]"] > 0).sum())} for c in ["MC5", "L", "P2"]}
    V[f"C3_{sname}"] = {"HT_wins_over_MC5": int((x["diff[HT-MC5]"] > 0).sum()), "ci_above_0": int((x["lo[HT-MC5]"] > 0).sum())}
    V[f"medians_{sname}"] = {k: round(float(x[f"rho[{k}]"].median()), 4) for k in ["H", "HT", "L", "MC5", "P2"]}
V["C2_pass"] = bool(all(V[f"C2_{s}"][c]["wins"] == 20 and V[f"C2_{s}"][c]["ci_above_0"] >= 18 for s in DISJ for c in ["MC5", "L", "P2"]))
V["C3_pass"] = bool(all(V[f"C3_{s}"]["HT_wins_over_MC5"] >= 17 for s in DISJ))
safe_call(lambda: json.dump(V, open(P("rev2", "verdict.json"), "w"), indent=1))
print(json.dumps(V, indent=1))
print("Files to upload: rev2_verdict.json, rev2_boundary_checks.tsv, rev2_seedsens_by_subset.tsv, rev2_seedsens_disjoint.tsv,"
      " and the 24 files rev2_overlap_*.tsv.gz")
