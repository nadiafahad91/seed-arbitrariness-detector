# ==== IJIES revision, Cell A (pre-registered 5 Dec 2026): analyses R1 to R6 from files already on Drive ====
# CPU runtime is enough. Standalone: paste into a fresh Colab session and run on its own.
# Reads only the Drive folder pcr_rec_gate1b. Writes rev_*.tsv and rev_summary.json there. Resumable per partition.
import os, json, time, gc
import numpy as np, pandas as pd
from scipy.stats import rankdata
import lightgbm as lgb
from google.colab import drive
drive.mount('/content/drive')

OUT_DIR = "/content/drive/MyDrive/pcr_rec_gate1b"
SFX, SPLIT_SEED = "", 42
DATASETS = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
BBS = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
OLD_BB, OLD_SEEDS = ["SASRec", "GRU4Rec", "DAE"], [42, 1, 2, 3, 4]
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
MH_FEATS = ["S1_log_hist_len", "S2_hist_popularity", "S5_d_neg_margin", "S6_g_gap10_raw", "S7_g_gap10_norm"]
FEATS = CHEAP + ["MC5"]
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
CAP, BOOT, BUDGET = 50000, 1000, 0.20
PARTS = {"A": (42, 1, [5, 6, 7, 8, 9]), "B": (5, 6, [42, 1, 2, 3, 4]),
         "C": (7, 6, [42, 1, 2, 3, 4]), "D": (9, 8, [42, 1, 2, 3, 4])}

def P(prefix, name): return os.path.join(OUT_DIR, f"{prefix}{SFX}_{name}")
def rv(name): return P("rev", name)
def safe_call(fn, *a, tries=6, **kw):
    for k in range(tries):
        try: return fn(*a, **kw)
        except (OSError, ValueError, EOFError) as e:
            print(f"  Drive access failed ({type(e).__name__}), remounting, attempt {k + 1}/{tries}"); gc.collect(); time.sleep(10)
            try: drive.mount('/content/drive', force_remount=True)
            except Exception as e2: print("  remount error:", e2)
    raise RuntimeError("Drive access failed repeatedly")
def exists(p): return safe_call(os.path.exists, p)
def is_old(bb, s): return bb in OLD_BB and s in OLD_SEEDS
def tier1(ds, bb, s):
    p = P("gate1b", f"tier1_{ds}_{bb}_seed{s}.pkl") if is_old(bb, s) else P("gate3", f"tier1_{ds}_{bb}_seed{s}.pkl")
    return safe_call(pd.read_pickle, p).reset_index(drop=True)
def top50(ds, bb, s):
    p = P("alt1g2", f"top50_{ds}_{bb}_seed{s}.npz") if is_old(bb, s) else P("gate3", f"top50_{ds}_{bb}_seed{s}.npz")
    def rd(q):
        with np.load(q) as z: return z["ids"].astype(np.int32).copy(), z["logit"].astype(np.float64).copy()
    return safe_call(rd, p)
def mc5(ds, bb, s, cf):
    if "u_topk_instability_T5" in cf.columns: return cf["u_topk_instability_T5"].values.astype(float)
    if s == 42 and bb in OLD_BB:
        def rd(q):
            with np.load(q) as z: return z["inst"][3].copy()            # T order 1, 2, 3, 5, 10, 20
        return safe_call(rd, P("alt1x", f"mcT_{ds}_{bb}_seed42.npz"))
    raise KeyError(f"no MC5 for {ds} {bb} seed {s}")
def inter(a, b, chunk=20000):
    o = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]; o[i:i + chunk] = (x[:, :, None] == y[:, None, :]).sum((1, 2))
    return o
def jac(a, b): c = inter(a, b); return c / (20 - c)
def sp(x, y):
    r = np.corrcoef(rankdata(x), rankdata(y))[0, 1]; return float(r) if np.isfinite(r) else np.nan
def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
def pct(v): return (rankdata(v) - 0.5) / len(v)
def pct_against(ref, v):
    # place v on the empirical distribution of ref (mid-rank convention, as pct)
    r = np.sort(ref); lo = np.searchsorted(r, v, "left"); hi = np.searchsorted(r, v, "right")
    return (lo + hi) / 2 / len(r)
def flags(score, frac=BUDGET):
    k = int(round(frac * len(score))); f = np.zeros(len(score), bool); f[np.argsort(-score, kind="stable")[:k]] = True; return f
def prec(score, y, frac=BUDGET):
    f, t = flags(score, frac), flags(y, frac); return float((f & t).sum() / max(f.sum(), 1))
def boot(fn_pairs, m):
    rng = np.random.default_rng(SPLIT_SEED); out = {k: [] for k in fn_pairs}
    for _ in range(BOOT):
        i = rng.integers(0, m, m)
        for k, fn in fn_pairs.items(): out[k].append(fn(i))
    return {k: ci(v) for k, v in out.items()}
def boot_rho_diffs(pr, yb, comps, m):
    # one rank of y per resample, one rank per detector per resample, then all differences
    rng = np.random.default_rng(SPLIT_SEED); need = sorted({k for ab in comps.values() for k in ab}); out = {c: [] for c in comps}
    for _ in range(BOOT):
        i = rng.integers(0, m, m); ry = rankdata(yb[i])
        rho = {k: np.corrcoef(rankdata(pr[k][i]), ry)[0, 1] for k in need}
        for c, (a, b) in comps.items(): out[c].append(rho[a] - rho[b])
    return {c: ci(v) for c, v in out.items()}
def ols_fit(X, y):
    A = np.column_stack([np.ones(len(X)), X]); return np.linalg.lstsq(A, y, rcond=None)[0]
def ols_pred(w, X): return np.column_stack([np.ones(len(X)), X]) @ w

# ---------------- per-pair features for any reference seed ----------------
def base_hist(ds, bb):
    # S1 and S2 depend on the data only; taken from the Gate 6 feature files (same user order)
    with np.load(P("gate6", f"feat_{ds}_{bb}.npz")) as z: return z["S1_log_hist_len"].copy(), z["S2_hist_popularity"].copy()
def features(ds, bb, part):
    ref, p2s, outs = PARTS[part]
    fp = rv(f"feat_{part}_{ds}_{bb}.npz")
    if exists(fp):
        def rd(q):
            with np.load(q) as z: return {k: z[k].copy() for k in z.files}
        return safe_call(rd, fp)
    cf = tier1(ds, bb, ref); n = len(cf); s1, s2 = base_hist(ds, bb); assert len(s1) == n, "user order mismatch"
    ids, L = top50(ds, bb, ref); span = np.maximum(L[:, 0] - L[:, 49], 1e-12)
    F = {"S1_log_hist_len": s1, "S2_hist_popularity": s2,
         "S3_d_entropy": cf.d_entropy.values.astype(float), "S4_d_one_minus_maxp": cf.d_one_minus_maxp.values.astype(float),
         "S5_d_neg_margin": cf.d_neg_margin.values.astype(float),
         "S6_g_gap10_raw": -(L[:, 9] - L[:, 10]), "S7_g_gap10_norm": -(L[:, 9] - L[:, 10]) / span,
         "S8_g_top20_flat": -(L[:, 0] - L[:, 19]) / span, "MC5": mc5(ds, bb, ref, cf)}
    o = {s: top50(ds, bb, s)[0][:, :10] for s in outs}
    F["y"] = 1 - np.mean([jac(o[a], o[b]) for k, a in enumerate(outs) for b in outs[k + 1:]], 0)
    F["P2"] = 1 - jac(ids[:, :10], top50(ds, bb, p2s)[0][:, :10])
    F["half_B"] = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5
    F["zero_span"] = (L[:, 0] - L[:, 49]) < 1e-9
    F["test_in_hist"] = ~np.isfinite(cf.rank_cf.values.astype(float)) if "rank_cf" in cf.columns else np.zeros(n, bool)
    safe_call(np.savez, fp, **F)
    return F

# ---------------- transferred detectors (Gate 6 recipe and the R1 variants) ----------------
def transfer_scores(allF, held, feats, mode):
    # mode: "gate6" | "strict" (R1a) | "fixed" (R1b). Returns predictions for half B of `held`.
    rng = np.random.default_rng(SPLIT_SEED); Xs, ys = [], []
    for ds, F in allF.items():
        if ds == held: continue
        if mode == "strict":
            hA = ~F["half_B"].astype(bool)
            X = np.column_stack([pct(F[k][hA]) for k in feats]); y = pct(F["y"][hA])
        else:
            X = np.column_stack([pct(F[k]) for k in feats]); y = pct(F["y"])
        idx = rng.choice(len(y), min(len(y), CAP), replace=False); Xs.append(X[idx]); ys.append(y[idx])
    Xs, ys = np.vstack(Xs), np.concatenate(ys)
    T = allF[held]; hB = T["half_B"].astype(bool); hA = ~hB
    if mode == "gate6": Xt = np.column_stack([pct(T[k]) for k in feats])[hB]
    else:               Xt = np.column_stack([pct_against(T[k][hA], T[k][hB]) for k in feats])
    tree = lgb.LGBMRegressor(**LGB).fit(Xs, ys).predict(Xt)
    lin = ols_pred(ols_fit(Xs[:, [feats.index(k) for k in MH_FEATS]], ys), Xt[:, [feats.index(k) for k in MH_FEATS]]) \
          if all(k in feats for k in MH_FEATS) else None
    s2 = 1.0 if sp(Xs[:, feats.index("S2_hist_popularity")], ys) >= 0 else -1.0
    return tree, lin, s2

# ================= R2 + R3 + R1 per partition =================
rows, flagsets = [], {}
for part in PARTS:
    cp = rv(f"cache_part_{part}.json")
    if exists(cp):
        rows += safe_call(lambda p: json.load(open(p)), cp); print(f"partition {part}: cached"); continue
    prow = []
    for bb in BBS:
        try:
            allF = {ds: features(ds, bb, part) for ds in DATASETS}
        except (KeyError, FileNotFoundError) as e:
            print(f"  partition {part} {bb}: skipped ({e})"); continue
        for ds in DATASETS:
            F = allF[ds]; hB = F["half_B"].astype(bool); hA = ~hB; y = F["y"]; yb = y[hB]; m = len(yb)
            X = np.column_stack([F[k] for k in FEATS]); Xc = np.column_stack([F[k] for k in CHEAP])
            Xm = np.column_stack([pct(F[k]) for k in MH_FEATS])
            pr = {"H": lgb.LGBMRegressor(**LGB).fit(X[hA], y[hA]).predict(X[hB]),
                  "L": lgb.LGBMRegressor(**LGB).fit(Xc[hA], y[hA]).predict(Xc[hB]),
                  "MH": ols_pred(ols_fit(Xm[hA], pct(y)[hA]), Xm[hB]),
                  "MC5": F["MC5"][hB], "P2": F["P2"][hB]}
            HT, MHT, s2sign = transfer_scores(allF, ds, FEATS, "gate6")
            LT, _, _ = transfer_scores(allF, ds, CHEAP, "gate6")
            pr.update({"HT": HT, "MHT": MHT, "LT": LT, "S2": s2sign * F["S2_hist_popularity"][hB]})
            if part == "B":
                pr["HT_strict"] = transfer_scores(allF, ds, FEATS, "strict")[0]
                pr["HT_fixed"] = transfer_scores(allF, ds, FEATS, "fixed")[0]
            r = {"partition": part, "dataset": ds, "backbone": bb, "n_half_B": int(m)}
            for k, v in pr.items(): r[f"rho[{k}]"] = sp(v, yb); r[f"prec20[{k}]"] = prec(v, yb)
            comps = {"H-MC5": ("H", "MC5"), "H-L": ("H", "L"), "H-P2": ("H", "P2"), "HT-MC5": ("HT", "MC5")}
            if part == "B": comps.update({"HT-MHT": ("HT", "MHT"), "HT-LT": ("HT", "LT"), "HT-S2": ("HT", "S2"),
                                          "HTs-MC5": ("HT_strict", "MC5"), "HTf-MC5": ("HT_fixed", "MC5")})
            d = boot_rho_diffs(pr, yb, comps, m)
            for c, (lo, hi) in d.items(): r[f"diff[{c}]"] = r[f"rho[{comps[c][0]}]"] - r[f"rho[{comps[c][1]}]"]; r[f"lo[{c}]"], r[f"hi[{c}]"] = lo, hi
            if part == "B":
                pci = boot({k: (lambda i, k=k: prec(pr[k][i], yb[i])) for k in ["H", "HT", "MC5", "P2", "S2", "LT", "MHT"]}, m)
                for k, (lo, hi) in pci.items(): r[f"prec20_lo[{k}]"], r[f"prec20_hi[{k}]"] = lo, hi
                r["share_test_in_hist"] = float(F["test_in_hist"].mean()); r["share_zero_span"] = float(F["zero_span"].mean())
            prow.append(r); flagsets[(part, ds, bb)] = flags(pr["H"])
            print(f"  {part} {ds:26s} {bb:8s} | H {r['rho[H]']:.3f} MC5 {r['rho[MC5]']:.3f} L {r['rho[L]']:.3f} P2 {r['rho[P2]']:.3f} "
                  f"HT {r['rho[HT]']:.3f} MHT {r['rho[MHT]']:.3f} | prec20 H {r['prec20[H]']:.2f} HT {r['prec20[HT]']:.2f}")
        del allF; gc.collect()
    safe_call(lambda o, p: json.dump(o, open(p, "w")), prow, cp); rows += prow
R = pd.DataFrame(rows); safe_call(R.to_csv, rv("partitions.tsv"), sep="\t", index=False)

# flag agreement of H between partitions (half-B users, same pair)
agree = []
for ds in DATASETS:
    for bb in BBS:
        fs = {p: flagsets.get((p, ds, bb)) for p in PARTS}
        if any(v is None for v in fs.values()):                     # partitions loaded from cache: recompute H flags
            for p in PARTS:
                if fs[p] is None and exists(rv(f"feat_{p}_{ds}_{bb}.npz")):
                    F = features(ds, bb, p); hB = F["half_B"].astype(bool); hA = ~hB
                    X = np.column_stack([F[k] for k in FEATS]); fs[p] = flags(lgb.LGBMRegressor(**LGB).fit(X[hA], F["y"][hA]).predict(X[hB]))
        ks = [p for p in PARTS if fs[p] is not None]
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                fa, fb = fs[a], fs[b]; agree.append({"dataset": ds, "backbone": bb, "pa": a, "pb": b,
                                                     "jaccard_flags": float((fa & fb).sum() / max((fa | fb).sum(), 1))})
A = pd.DataFrame(agree); safe_call(A.to_csv, rv("flag_agreement.tsv"), sep="\t", index=False)

# ================= R4 accuracy equivalence and R5 intersections, all ten seeds =================
acc_rows, int_rows, dec_rows = [], [], []
for ds in DATASETS:
    for bb in BBS:
        cp = rv(f"cache_seeds_{ds}_{bb}.json")
        if exists(cp):
            c = safe_call(lambda p: json.load(open(p)), cp); acc_rows += c["acc"]; int_rows += c["int"]; dec_rows += c["dec"]
            print(f"  seeds {ds} {bb}: cached"); continue
        lists, nd = {}, {}
        for s in SEEDS:
            lists[s] = top50(ds, bb, s)[0][:, :10]
            r = tier1(ds, bb, s).rank_cf.values.astype(float); nd[s] = float(np.where(r <= 10, 1 / np.log2(r + 1), 0).mean())
        mean_nd = np.mean(list(nd.values())); acc, intr = [], []
        for i, a in enumerate(SEEDS):
            for b in SEEDS[i + 1:]:
                c_ = inter(lists[a], lists[b]); dis = float(1 - np.mean(c_ / (20 - c_)))
                eq = abs(nd[a] - nd[b]) <= 0.02 * mean_nd
                acc.append({"dataset": ds, "backbone": bb, "sa": a, "sb": b, "ndcg_a": nd[a], "ndcg_b": nd[b], "equivalent": bool(eq), "dis10": dis})
                intr.append({"dataset": ds, "backbone": bb, "sa": a, "sb": b, "mean_shared": float(c_.mean()),
                             "median_shared": float(np.median(c_)), "share_le4": float((c_ <= 4).mean())})
        # single-reference deciles (characterisation seeds)
        ref, outs = (42, [1, 2, 3, 4]) if bb == "BERT4Rec" else (5, [6, 7, 8, 9])
        u20 = tier1(ds, bb, ref)["u_topk_instability"].values.astype(float)
        dis_u = 1 - np.mean([jac(lists[a], lists[b]) for k, a in enumerate(outs) for b in outs[k + 1:]], 0)
        hB = np.random.default_rng(SPLIT_SEED).random(len(u20)) >= 0.5
        dq = pd.qcut(rankdata(u20[hB]), 10, labels=False) + 1
        dec = [{"dataset": ds, "backbone": bb, "reference": ref, "decile": int(q), "mean_dis10": float(dis_u[hB][dq == q].mean())} for q in range(1, 11)]
        safe_call(lambda o, p: json.dump(o, open(p, "w")), {"acc": acc, "int": intr, "dec": dec}, cp)
        acc_rows += acc; int_rows += intr; dec_rows += dec
        print(f"  seeds {ds:26s} {bb:8s} | NDCG range {min(nd.values()):.4f} to {max(nd.values()):.4f} | "
              f"equivalent pairs {sum(a['equivalent'] for a in acc)}/45 | median shared {np.median([x['median_shared'] for x in intr]):.1f}")
        del lists; gc.collect()
ACC, INT, DEC = pd.DataFrame(acc_rows), pd.DataFrame(int_rows), pd.DataFrame(dec_rows)
for T, nm in [(ACC, "accuracy_equivalence"), (INT, "intersections"), (DEC, "single_reference_deciles")]:
    safe_call(T.to_csv, rv(f"{nm}.tsv"), sep="\t", index=False)

# ================= summary against the pre-registered criteria =================
def cnt(T, c): return int((T[f"lo[{c}]"] > 0).sum())
S = {"R2_partitions": {}}
for p in PARTS:
    T = R[R.partition == p]
    if len(T) == 0: continue
    S["R2_partitions"][p] = {"pairs": len(T), **{f"median_rho[{k}]": round(float(T[f"rho[{k}]"].median()), 4)
                             for k in ["H", "L", "MC5", "P2", "HT", "LT", "MHT", "MH", "S2"]},
                             **{f"pairs_CI_above_0[{c}]": cnt(T, c) for c in ["H-MC5", "H-L", "H-P2", "HT-MC5", "HT-MHT", "HT-LT"] if f"lo[{c}]" in T and T[f"lo[{c}]"].notna().any()}}
S["R2_recur_across_retraining"] = all(v["pairs_CI_above_0[H-MC5]"] >= 14 and v["pairs_CI_above_0[H-L]"] >= 14 and v["pairs_CI_above_0[H-P2]"] >= 14
                                      for v in S["R2_partitions"].values())
S["R2_flag_agreement_median_jaccard"] = round(float(A.jaccard_flags.median()), 4) if len(A) else None
B = R[R.partition == "B"]
S["R1"] = {v: {"median_rho": round(float(B[f"rho[{k}]"].median()), 4), "pairs_beat_MC5": cnt(B, c),
               "holds": bool(abs(B[f"rho[{k}]"].median() - 0.76) <= 0.02 and cnt(B, c) >= 14)}
           for v, k, c in [("gate6", "HT", "HT-MC5"), ("strict_R1a", "HT_strict", "HTs-MC5"), ("fixed_R1b", "HT_fixed", "HTf-MC5")]}
S["R3_precision_at_20pct_median"] = {k: round(float(B[f"prec20[{k}]"].median()), 4) for k in ["H", "HT", "MC5", "P2", "S2", "LT", "MHT"]}
S["R3_tree_adds_value"] = bool(cnt(B, "HT-MHT") >= 14)
eqm = ACC.groupby(["dataset", "backbone"]).apply(lambda g: pd.Series({"n_eq": int(g.equivalent.sum()), "all": g.dis10.mean(),
                                                                       "eq": g.loc[g.equivalent, "dis10"].mean()}))
has = eqm[eqm.n_eq > 0]
S["R4"] = {"share_equivalent_seed_pairs": round(float(ACC.equivalent.mean()), 4), "pairs_with_equivalent": int(len(has)),
           "pairs_ratio_ge_0.9": int((has["eq"] / has["all"] >= 0.9).sum()),
           "persists": bool((has["eq"] / has["all"] >= 0.9).sum() >= min(18, len(has))),
           "ndcg_cv_median": round(float(ACC.groupby(["dataset", "backbone"]).apply(
               lambda g: np.std(pd.concat([g.ndcg_a, g.ndcg_b]).unique()) / np.mean(pd.concat([g.ndcg_a, g.ndcg_b]).unique())).median()), 4)}
S["R5_intersection"] = {"median_of_pair_medians_shared": float(INT.groupby(["dataset", "backbone"]).median_shared.median().median()),
                        "median_of_pair_means_shared": round(float(INT.groupby(["dataset", "backbone"]).mean_shared.median().median()), 3)}
S["R5_boundary"] = {"share_test_in_hist_by_dataset": B.groupby("dataset").share_test_in_hist.max().round(5).to_dict(),
                    "max_share_zero_span": float(B.share_zero_span.max())}
S["R5_deciles_monotone_pairs"] = int(sum(np.all(np.diff(g.sort_values("decile").mean_dis10.values) >= -0.005)
                                         for _, g in DEC.groupby(["dataset", "backbone"])))
S["R6_leave_one_out_median_rho_H"] = {**{f"without {d}": round(float(B[B.dataset != d]["rho[H]"].median()), 4) for d in DATASETS},
                                      **{f"without {b}": round(float(B[B.backbone != b]["rho[H]"].median()), 4) for b in BBS}}
safe_call(lambda o, p: json.dump(o, open(p, "w"), indent=2), S, rv("summary.json"))
print(json.dumps(S, indent=2))
print("outputs ->", OUT_DIR, "(rev_*.tsv, rev_summary.json)")
