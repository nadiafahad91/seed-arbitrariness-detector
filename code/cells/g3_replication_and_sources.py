# ==== Gate 3 analysis (pre-registered 20 Nov 2026): W1 to W6, CPU only, standalone ====
# Paste into a fresh Colab session (no GPU needed) and run on its own. Reads only the Drive folder pcr_rec_gate1b.
# Resumable: each pair's bootstrap result is cached on Drive (gate3_cache_*.json), so a restart continues.
import os, json, time, gc
import numpy as np, pandas as pd
from scipy.stats import rankdata, t as student_t
import matplotlib.pyplot as plt
from google.colab import drive
drive.mount('/content/drive')

OUT_DIR    = "/content/drive/MyDrive/pcr_rec_gate1b"
SFX        = ""                       # "_smoke" for the code check only
DATASETS   = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
OLD_BB     = ["SASRec", "GRU4Rec", "DAE"]
OLD_SEEDS  = [42, 1, 2, 3, 4]
NEW_SEEDS  = [5, 6, 7, 8, 9]
W6_DATASETS, W6_BACKBONES, W6_VARIANTS = ["ML-1M", "Video_Games"], ["SASRec", "GRU4Rec"], [1, 2, 3]
SPLIT_SEED, N_BOOT = 42, 1000
PRED  = "u_topk_instability"
GEOM  = ["g_gap10_raw", "g_gap10_norm", "g_top20_flat", "d_entropy"]

def P(prefix, name): return os.path.join(OUT_DIR, f"{prefix}{SFX}_{name}")
def safe_call(fn, *args, tries=6, **kw):
    for k in range(tries):
        try:
            return fn(*args, **kw)
        except (OSError, ValueError, EOFError) as e:
            print(f"  Drive access failed ({type(e).__name__}), remounting, attempt {k + 1}/{tries}")
            gc.collect(); time.sleep(10)
            try: drive.mount('/content/drive', force_remount=True)
            except Exception as e2: print("  remount error:", e2)
    raise RuntimeError("Drive access failed repeatedly")
def read_json(p):
    with open(p) as f: return json.load(f)
def write_json(o, p):
    with open(p, "w") as f: json.dump(o, f)

# ---------- loaders: one place that knows where every model's files are ----------
def tier1(ds, bb, s):
    if bb in OLD_BB and s in OLD_SEEDS: return safe_call(pd.read_pickle, P("gate1b", f"tier1_{ds}_{bb}_seed{s}.pkl")).reset_index(drop=True)
    return safe_call(pd.read_pickle, P("gate3", f"tier1_{ds}_{bb}_seed{s}.pkl")).reset_index(drop=True)
def _npz(path, keys):
    def rd(p):
        with np.load(p) as z: return {k: z[k].copy() for k in keys}
    return safe_call(rd, path)
def top50(ds, bb, s, logits=True):
    path = P("alt1g2", f"top50_{ds}_{bb}_seed{s}.npz") if (bb in OLD_BB and s in OLD_SEEDS) else P("gate3", f"top50_{ds}_{bb}_seed{s}.npz")
    z = _npz(path, ["ids", "logit"] if logits else ["ids"])
    return z["ids"].astype(np.int32), (z["logit"].astype(np.float32) if logits else None)
def topk(ds, bb, s, k=10): return np.ascontiguousarray(top50(ds, bb, s, logits=False)[0][:, :k])
def mc5(ds, bb):                                    # u_topk_instability after 5 passes, seed 42
    if bb in OLD_BB: return _npz(P("alt1x", f"mcT_{ds}_{bb}_seed42.npz"), ["inst"])["inst"][3]   # T order 1,2,3,5,10,20
    return tier1(ds, bb, 42)["u_topk_instability_T5"].values

# ---------- statistics ----------
CHUNK = 20000                                       # users per block, keeps the broadcast small
def jac(a, b):
    out_ = np.empty(len(a))
    for i in range(0, len(a), CHUNK):
        x, y = a[i:i + CHUNK], b[i:i + CHUNK]
        inter = (x[:, :, None] == y[:, None, :]).sum((1, 2)); out_[i:i + CHUNK] = inter / (2 * a.shape[1] - inter)
    return out_
def ao(a, b):                                       # average overlap at depth k
    k = a.shape[1]; acc = np.zeros(len(a))
    for d in range(1, k + 1):
        for i in range(0, len(a), CHUNK):
            acc[i:i + CHUNK] += (a[i:i + CHUNK, :d, None] == b[i:i + CHUNK, None, :d]).sum((1, 2)) / d
    return acc / k
def dis(lists, sim=jac):
    s = list(lists); pr = [(i, j) for n, i in enumerate(s) for j in s[n + 1:]]
    acc = np.zeros(len(lists[s[0]]))
    for i, j in pr: acc += sim(lists[i], lists[j])
    return 1 - acc / len(pr)
def mem():
    try:
        import psutil; return f"RAM {psutil.Process().memory_info().rss / 1e9:.1f} GB"
    except Exception: return ""
def spearman(x, y):
    r = np.corrcoef(rankdata(x), rankdata(y))[0, 1]; return r if np.isfinite(r) else np.nan
def partial(x, y, Z):
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - R @ np.linalg.lstsq(R, rx, rcond=None)[0]; ey = ry - R @ np.linalg.lstsq(R, ry, rcond=None)[0]
    r = np.corrcoef(ex, ey)[0, 1]; return r if np.isfinite(r) else np.nan
def ci(v): v = np.asarray(v, float); v = v[np.isfinite(v)]; return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)
def halves(n):
    hb = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5; return ~hb, hb
def geometry(logit, cf):
    L = logit.astype(np.float64); span = np.maximum(L[:, 0] - L[:, 49], 1e-12)
    return {"g_gap10_raw": -(L[:, 9] - L[:, 10]), "g_gap10_norm": -(L[:, 9] - L[:, 10]) / span,
            "g_top20_flat": -(L[:, 0] - L[:, 19]) / span, "d_entropy": cf["d_entropy"].values.astype(float)}

def core_test(key, ds, bb, ref, outcome_seeds):
    # C1, C2, A1 exactly as Gates 1 and 2; cached on Drive
    cpath = P("gate3", f"cache_{key}.json")
    if safe_call(os.path.exists, cpath): return safe_call(read_json, cpath)
    cf = tier1(ds, bb, ref); _, lg = top50(ds, bb, ref)
    lists = {s: topk(ds, bb, s) for s in outcome_seeds}
    d = dis(lists); hA, hB = halves(len(cf))
    geo = geometry(lg, cf); rhoA = {g: spearman(geo[g][hA], d[hA]) for g in GEOM}
    gstar = max(rhoA, key=lambda g: -np.inf if not np.isfinite(rhoA[g]) else rhoA[g])
    rank = cf.rank_cf.values.astype(float); rank[~np.isfinite(rank)] = rank[np.isfinite(rank)].max() + 1
    x = cf[PRED].values.astype(float)[hB]; y = d[hB]; g = geo[gstar][hB]
    Z2 = np.column_stack([np.log(cf.hist_len.values.astype(float))[hB], np.log(rank)[hB]]); Z3 = np.column_stack([g, Z2])
    m = len(y); rng = np.random.default_rng(SPLIT_SEED); b1, b2, b3 = [], [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, m, m); b1.append(spearman(x[i], y[i])); b2.append(partial(x[i], y[i], Z2[i])); b3.append(partial(x[i], y[i], Z3[i]))
    r1, r2, r3 = spearman(x, y), partial(x, y, Z2), partial(x, y, Z3)
    z = lambda v: np.arctanh(np.clip(np.asarray(v, float), -0.999999, 0.999999))
    res = {"key": key, "dataset": ds, "backbone": bb, "ref": ref, "outcome_seeds": outcome_seeds, "n_half_B": int(m),
           "median_dis10": float(np.median(y)), "G_star": gstar,
           "C1_rho": r1, "C1_lo": ci(b1)[0], "C1_hi": ci(b1)[1], "C1_pass": bool(r1 >= 0.30 and ci(b1)[0] > 0),
           "C2_partial": r2, "C2_lo": ci(b2)[0], "C2_hi": ci(b2)[1], "C2_pass": bool(r2 >= 0.15 and ci(b2)[0] > 0),
           "A1_partial": r3, "A1_lo": ci(b3)[0], "A1_hi": ci(b3)[1], "A1_pass": bool(r3 >= 0.15 and ci(b3)[0] > 0),
           "C1_z_se": float(np.nanstd(z(b1))), "C2_z_se": float(np.nanstd(z(b2))), "A1_z_se": float(np.nanstd(z(b3)))}
    res = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in res.items()}
    safe_call(write_json, res, cpath)
    del cf, lg, lists, d, geo; gc.collect()
    return res

def show(r): print(f"  [{mem()}] {r['dataset']:26s} {r['backbone']:8s} ref {r['ref']:2d} | median Dis {r['median_dis10']:.3f} | "
                   f"C1 {r['C1_rho']:.3f} [{r['C1_lo']:.3f}] | C2 {r['C2_partial']:.3f} [{r['C2_lo']:.3f}] | "
                   f"A1 {r['A1_partial']:.3f} [{r['A1_lo']:.3f}] G*={r['G_star']}")
t0 = time.time()

# ================= W1: replication on unseen seeds (primary) =================
print("W1: reference seed 5, outcome seeds 6 to 9")
W1 = [core_test(f"W1_{ds}_{bb}", ds, bb, 5, [6, 7, 8, 9]) for ds in DATASETS for bb in OLD_BB]
for r in W1: show(r)
W1 = pd.DataFrame(W1)
w1c = {c: int(W1[f"{c}_pass"].sum()) for c in ["C1", "C2", "A1"]}
W1_pass = all(v >= 10 for v in w1c.values())
print(f"W1 counts (of 15): {w1c} -> {'PASS' if W1_pass else 'FAIL'}  ({(time.time() - t0) / 60:.0f} min)")
w1d = []                                            # descriptive: reference 42, outcome all 9 other seeds
for ds in DATASETS:
    for bb in OLD_BB:
        cf = tier1(ds, bb, 42); _, hB = halves(len(cf))
        d = dis({s: topk(ds, bb, s) for s in [1, 2, 3, 4] + NEW_SEEDS})
        w1d.append({"dataset": ds, "backbone": bb, "rho_ref42_9seeds": spearman(cf[PRED].values[hB], d[hB]),
                    "median_dis10_9seeds": float(np.median(d[hB]))})
W1 = W1.merge(pd.DataFrame(w1d), on=["dataset", "backbone"])
safe_call(W1.to_csv, P("gate3", "W1.tsv"), sep="\t", index=False)

# ================= W2: BERT4Rec (primary) =================
print("W2: BERT4Rec, reference 42 (outcome 1 to 4) and reference 5 (outcome 6 to 9)")
W2 = []
for ds in DATASETS:
    for ref, outs in [(42, [1, 2, 3, 4]), (5, [6, 7, 8, 9])]:
        r = core_test(f"W2_{ds}_ref{ref}", ds, "BERT4Rec", ref, outs); show(r); W2.append(r)
W2 = pd.DataFrame(W2)
cal = safe_call(pd.read_csv, P("alt1x", "calibration.tsv"), sep="\t")
q = []
for ds in DATASETS:
    nd = []
    for s in [42] + [1, 2, 3, 4] + NEW_SEEDS:
        rk = tier1(ds, "BERT4Rec", s).rank_cf.values.astype(float)
        nd.append(float(np.mean(np.where(rk <= 10, 1 / np.log2(np.minimum(rk, 1e9) + 1), 0)))); gc.collect()
    c = cal[cal.dataset == ds]
    q.append({"dataset": ds, "bert4rec_ndcg10_mean": float(np.mean(nd)),
              "sasrec_ndcg10_mean": float(c[c.backbone == "SASRec"].test_ndcg10.mean()), "mostpop_ndcg10": float(c.mostpop_ndcg10.iloc[0])})
W2 = W2.merge(pd.DataFrame(q), on="dataset")
safe_call(W2.to_csv, P("gate3", "W2.tsv"), sep="\t", index=False)
w2p = W2[W2.ref == 42]; w2c = {c: int(w2p[f"{c}_pass"].sum()) for c in ["C1", "C2", "A1"]}
w2r = W2[W2.ref == 5]; w2c5 = {c: int(w2r[f"{c}_pass"].sum()) for c in ["C1", "C2", "A1"]}
W2_pass = all(v >= 4 for v in w2c.values())
print(f"W2 counts (of 5), reference 42: {w2c} -> {'PASS' if W2_pass else 'FAIL'} | reference 5 (reported): {w2c5}")

# ================= W3: two-model baseline versus MC with 5 passes =================
print("W3: P2 (seeds 42 vs 1) versus MC5 (seed 42), outcome seeds 5 to 9")
W3 = []
for ds in DATASETS:
    for bb in OLD_BB + ["BERT4Rec"]:
        cp3 = P("gate3", f"cache_W3_{ds}_{bb}.json")
        if safe_call(os.path.exists, cp3):
            W3.append(safe_call(read_json, cp3)); print(f"  {ds:26s} {bb:8s} | cached"); continue
        l42, l1 = topk(ds, bb, 42), topk(ds, bb, 1)
        p2 = 1 - jac(l42, l1); m5 = np.asarray(mc5(ds, bb), float)
        d = dis({s: topk(ds, bb, s) for s in NEW_SEEDS})
        _, hB = halves(len(d)); x1, x2, y = m5[hB], p2[hB], d[hB]; m = len(y)
        rng = np.random.default_rng(SPLIT_SEED); bd = []
        for _ in range(N_BOOT):
            i = rng.integers(0, m, m); bd.append(spearman(x1[i], y[i]) - spearman(x2[i], y[i]))
        r1, r2 = spearman(x1, y), spearman(x2, y); lo, hi = ci(bd)
        W3.append({"dataset": ds, "backbone": bb, "rho_MC5": float(r1), "rho_P2": float(r2), "diff": float(r1 - r2),
                   "diff_lo": float(lo), "diff_hi": float(hi), "competitive": bool(r1 >= 0.9 * r2), "better": bool(lo > 0)})
        safe_call(write_json, W3[-1], cp3); del l42, l1, p2, m5, d; gc.collect()
        print(f"  {ds:26s} {bb:8s} | MC5 {r1:.3f} | P2 {r2:.3f} | diff {r1 - r2:+.3f} [{lo:+.3f}, {hi:+.3f}]")
W3 = pd.DataFrame(W3); safe_call(W3.to_csv, P("gate3", "W3.tsv"), sep="\t", index=False)
w3 = {"competitive": int(W3.competitive.sum()), "better": int(W3.better.sum())}
W3_wording = ("MC5 better than one retrain" if w3["better"] >= 14 else
              "MC5 competitive with one retrain" if w3["competitive"] >= 14 else "one retrain is the better detector; MC5 is the cheaper one")
print(f"W3 counts (of 20): {w3} -> {W3_wording}")

# ================= W4: outcome-metric robustness =================
print("W4: C1 with AO@10, Jaccard@5, Jaccard@20 (reference 42, outcome 1 to 4)")
W4 = []
for ds in DATASETS:
    for bb in OLD_BB:
        cp4 = P("gate3", f"cache_W4_{ds}_{bb}.json")
        if safe_call(os.path.exists, cp4):
            W4 += safe_call(read_json, cp4); print(f"  {ds:26s} {bb:8s} | cached"); continue
        cf = tier1(ds, bb, 42); _, hB = halves(len(cf)); x = cf[PRED].values.astype(float)[hB]
        ids = {s: topk(ds, bb, s, 20) for s in [1, 2, 3, 4]}
        outs = {"AO@10": dis({s: v[:, :10] for s, v in ids.items()}, ao), "Jaccard@5": dis({s: v[:, :5] for s, v in ids.items()}),
                "Jaccard@20": dis({s: v[:, :20] for s, v in ids.items()})}
        for name, d in outs.items():
            y = d[hB]; m = len(y); rng = np.random.default_rng(SPLIT_SEED)
            b = [spearman(x[i], y[i]) for i in (rng.integers(0, m, m) for _ in range(N_BOOT))]
            r = spearman(x, y); W4.append({"dataset": ds, "backbone": bb, "metric": name, "rho": float(r), "lo": float(ci(b)[0]),
                                            "hi": float(ci(b)[1]), "pass": bool(r >= 0.30 and ci(b)[0] > 0)})
        safe_call(write_json, W4[-3:], cp4); del cf, ids, outs; gc.collect()
        print(f"  {ds:26s} {bb:8s} | " + " | ".join(f"{w['metric']} {w['rho']:.3f}" for w in W4[-3:]))
W4 = pd.DataFrame(W4); safe_call(W4.to_csv, P("gate3", "W4.tsv"), sep="\t", index=False)
w4 = W4.groupby("metric")["pass"].sum().astype(int).to_dict()
print(f"W4 counts (of 15): {w4}")

# ================= W5: random-effects pooled estimates =================
def dersimonian_laird(est, se):
    z = np.arctanh(np.clip(est, -0.999999, 0.999999)); v = np.asarray(se) ** 2; w = 1 / v; k = len(z)
    zf = np.sum(w * z) / np.sum(w); Q = np.sum(w * (z - zf) ** 2); C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / C); ws = 1 / (v + tau2); zr = np.sum(ws * z) / np.sum(ws); se_r = np.sqrt(1 / np.sum(ws))
    tq = student_t.ppf(0.975, k - 2); pi = (zr - tq * np.sqrt(tau2 + se_r ** 2), zr + tq * np.sqrt(tau2 + se_r ** 2))
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    return {"pooled": np.tanh(zr), "ci_lo": np.tanh(zr - 1.96 * se_r), "ci_hi": np.tanh(zr + 1.96 * se_r),
            "pi_lo": np.tanh(pi[0]), "pi_hi": np.tanh(pi[1]), "tau2": tau2, "I2": I2, "k": k}
pool = pd.concat([W1, W2[W2.ref == 42]], ignore_index=True)
W5 = []
for c, col, thr in [("C1", "C1_rho", 0.30), ("C2", "C2_partial", 0.15), ("A1", "A1_partial", 0.15)]:
    r = dersimonian_laird(pool[col].values, pool[f"{c}_z_se"].values); r.update({"claim": c, "threshold": thr, "supports": bool(r["ci_lo"] > thr)})
    W5.append(r); print(f"W5 {c}: pooled {r['pooled']:.3f} CI [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] PI [{r['pi_lo']:.3f}, {r['pi_hi']:.3f}] "
                        f"I2 {r['I2']:.2f} k {r['k']} -> {'supports' if r['supports'] else 'does not support'}")
W5 = pd.DataFrame(W5); safe_call(W5.to_csv, P("gate3", "W5.tsv"), sep="\t", index=False)

# ================= W6: source of arbitrariness =================
print("W6: per-source Dis@10 (outcomes from the three variant models of each condition, never BASE)")
SOURCES = ["INIT", "ORDER", "DROPOUT", "BIT", "HW"]
W6, null = [], {}
for ds in W6_DATASETS:
    for bb in W6_BACKBONES:
        f = lambda c: np.ascontiguousarray(_npz(P("gate3", f"top50_w6_{ds}_{bb}_{c}.npz"), ["ids"])["ids"][:, :10].astype(np.int32))
        base = f("BASE"); null[f"{ds}/{bb}"] = float((f("NULL") == base).all(1).mean())
        cf = safe_call(pd.read_pickle, P("gate3", f"tier1_w6_{ds}_{bb}_BASE.pkl")).reset_index(drop=True)
        _, hB = halves(len(cf)); u = cf[PRED].values.astype(float)[hB]
        D = {S: dis({v: f(f"{S}{v}") for v in W6_VARIANTS})[hB] for S in SOURCES + ["ALL"]}
        for S in SOURCES + ["ALL"]:
            W6.append({"dataset": ds, "backbone": bb, "source": S, "mean_dis10": float(D[S].mean()),
                       "share_users_changed": float((D[S] > 0).mean()),
                       "ratio_to_ALL": float(D[S].mean() / D["ALL"].mean()) if D["ALL"].mean() > 0 else np.nan,
                       "rho_with_ALL": spearman(D[S], D["ALL"]) if S != "ALL" else 1.0,
                       "rho_detector": spearman(u, D[S])})
        print(f"  {ds:12s} {bb:8s} | NULL identical {null[f'{ds}/{bb}']:.2%} | " +
              " ".join(f"{w['source']} {w['mean_dis10']:.3f}" for w in W6[-6:]))
W6 = pd.DataFrame(W6); safe_call(W6.to_csv, P("gate3", "W6.tsv"), sep="\t", index=False)
null_ok = all(v == 1.0 for v in null.values())
w6 = {}
for S in SOURCES:
    d = W6[W6.source == S]
    w6[S] = {"a_suffices": int((d.ratio_to_ALL >= 0.5).sum()), "b_same_users": int((d.rho_with_ALL >= 0.5).sum()),
             "c_detector": int((d.rho_detector >= 0.30).sum())}
print("W6-0 NULL exact in all combinations:", null_ok, null)
print("W6 counts (of 4 combinations; a criterion holds at >= 3):", json.dumps(w6))

# ================= decision (pre-registered) =================
if not W1_pass:   decision = "STOP: Gates 1 and 2 did not replicate on unseen seeds; reassess before writing"
elif W2_pass:     decision = "GO: claims general across 4 backbones and 10 seeds; write the paper"
else:             decision = "GO: claims restricted to SASRec, GRU4Rec, DAE; BERT4Rec reported as a boundary case"
border = {}
for k, v in {**{f"W1_{c}": n for c, n in w1c.items()}}.items():
    if v in (9, 10): border[k] = v
for k, v in w2c.items():
    if v in (3, 4): border[f"W2_{k}"] = v
for k, v in w3.items():
    if v in (13, 14): border[f"W3_{k}"] = v
verdict = {"W1_counts_of_15": w1c, "W1_pass": W1_pass, "W2_counts_of_5_ref42": w2c, "W2_counts_of_5_ref5": w2c5, "W2_pass": W2_pass,
           "W3_counts_of_20": w3, "W3_wording": W3_wording, "W4_counts_of_15": w4,
           "W5": W5[["claim", "pooled", "ci_lo", "ci_hi", "pi_lo", "pi_hi", "I2", "supports"]].round(4).to_dict("records"),
           "W6_null_exact": null_ok, "W6_null_share_identical": null, "W6_counts_of_4": w6,
           "borderline": border, "decision": decision}
safe_call(write_json, json.loads(json.dumps(verdict, default=lambda o: o.item() if hasattr(o, "item") else str(o))), P("gate3", "verdict.json"))
print(json.dumps(verdict, indent=2, default=str))

# ================= figures =================
fig, ax = plt.subplots(figsize=(13, 4)); xx = np.arange(len(W1)); w = 0.27
for k, (c, col, colr) in enumerate([("C1", "C1_rho", "#2f5d8a"), ("C2", "C2_partial", "#c07a2c"), ("A1", "A1_partial", "#5a8f4e")]):
    ax.bar(xx + (k - 1) * w, W1[col], w, label=f"{c} (reference 5, outcome 6 to 9)", color=colr)
ax.axhline(0.30, ls="--", color="#52514e", lw=1); ax.axhline(0.15, ls=":", color="#52514e", lw=1)
ax.set_xticks(xx); ax.set_xticklabels([f"{d[:12]}/{b}" for d, b in zip(W1.dataset, W1.backbone)], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("Spearman (half B)"); ax.legend(fontsize=8, frameon=False); plt.tight_layout()
safe_call(plt.savefig, P("gate3", "fig_W1.png"), dpi=150); plt.show()

fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, ((ds, bb), d) in zip(axes, W6.groupby(["dataset", "backbone"])):
    d = d.set_index("source").reindex(SOURCES + ["ALL"])
    ax.bar(range(len(d)), d.mean_dis10, color=["#6b6a66"] * 5 + ["#2f5d8a"])
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.index, rotation=45, fontsize=7); ax.set_title(f"{ds} / {bb}", fontsize=9)
axes[0].set_ylabel("mean Dis@10 among 3 variants (half B)"); plt.tight_layout()
safe_call(plt.savefig, P("gate3", "fig_W6.png"), dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(7, 3))
for k, r in W5.iterrows():
    ax.plot([r.pi_lo, r.pi_hi], [k, k], color="#b6b5b0", lw=6); ax.plot([r.ci_lo, r.ci_hi], [k, k], color="#2f5d8a", lw=3)
    ax.plot(r.pooled, k, "ko"); ax.axvline(r.threshold, ymin=(k) / 3, ymax=(k + 1) / 3, ls="--", color="#c07a2c")
ax.set_yticks(range(len(W5))); ax.set_yticklabels(W5.claim); ax.set_xlabel("pooled correlation (CI dark, prediction interval light)")
plt.tight_layout(); safe_call(plt.savefig, P("gate3", "fig_W5.png"), dpi=150); plt.show()
print(f"done in {(time.time() - t0) / 60:.0f} min -> {OUT_DIR}")
