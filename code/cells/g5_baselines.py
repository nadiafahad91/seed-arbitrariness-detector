# ==== Gate 5 (pre-registered 23 Nov 2026): the detector against explicit baselines, one unified comparison ====
# Run in the Gate 3 notebook (pcr_rec_gate3.ipynb) after its first 7 code cells only (configuration, Drive, setup, data,
# models, ranking pass, training). Do not run its W1/W2 or W6 cells. A CPU runtime is enough (no training, no GPU).
# Resumable: each pair's result is cached on Drive (gate5_cache_*.json). Drive only.
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

G5_BB = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
G5_REF, G5_P2, G5_OUT = 42, 1, [5, 6, 7, 8, 9]
G5_BOOT = 1000
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
OLD_BB, OLD_SEEDS = ["SASRec", "GRU4Rec", "DAE"], [42, 1, 2, 3, 4]
def g5(name): return os.path.join(OUT_DIR, f"gate5{SFX}_{name}")
def pth(prefix, name): return os.path.join(OUT_DIR, f"{prefix}{SFX}_{name}")
def is_old(bb, s): return bb in OLD_BB and s in OLD_SEEDS
def tier1_of(ds, bb, s):
    p = pth("gate1b", f"tier1_{ds}_{bb}_seed{s}.pkl") if is_old(bb, s) else g3(f"tier1_{ds}_{bb}_seed{s}.pkl")
    return safe_call(pd.read_pickle, p).reset_index(drop=True)
def top50_of(ds, bb, s):
    p = pth("alt1g2", f"top50_{ds}_{bb}_seed{s}.npz") if is_old(bb, s) else g3(f"top50_{ds}_{bb}_seed{s}.npz")
    def rd(q):
        with np.load(q) as z: return z["ids"].astype(np.int32).copy(), z["logit"].astype(np.float64).copy()
    return safe_call(rd, p)
def mc5_of(ds, bb, cf42):
    if bb in OLD_BB:
        def rd(q):
            with np.load(q) as z: return z["inst"][3].copy()            # T order 1, 2, 3, 5, 10, 20
        return safe_call(rd, pth("alt1x", f"mcT_{ds}_{bb}_seed42.npz"))
    return cf42["u_topk_instability_T5"].values
def jac(a, b, chunk=20000):
    o = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]; inter = (x[:, :, None] == y[:, None, :]).sum((1, 2)); o[i:i + chunk] = inter / (20 - inter)
    return o
def sp(x, y):
    r = np.corrcoef(rankdata(x), rankdata(y))[0, 1]; return float(r) if np.isfinite(r) else np.nan
def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)
def auroc(x, y):
    lab = (y >= np.quantile(y, 0.8)).astype(int); return float(roc_auc_score(lab, x)) if 0 < lab.sum() < len(lab) else np.nan

rows = []
for ds in DATASETS:
    todo = [bb for bb in G5_BB if not exists(g5(f"cache_{ds}_{bb}.json"))]
    D = load_dataset(ds) if todo else None
    for bb in G5_BB:
        cp = g5(f"cache_{ds}_{bb}.json")
        if exists(cp):
            rows.append(safe_call(lambda p: json.load(open(p)), cp)); print(f"  {ds:26s} {bb:8s} | cached"); continue
        cf = tier1_of(ds, bb, G5_REF); n = len(cf)
        assert n == len(D["users"]), "user order mismatch"
        if "user" in cf.columns: assert list(cf.user.values[:5]) == list(D["users"][:5]), "user order mismatch"
        ids42, L = top50_of(ds, bb, G5_REF); span = np.maximum(L[:, 0] - L[:, 49], 1e-12)
        logpop = np.log1p(D["pop"].astype(float))
        feats = {
            "S1_log_hist_len": np.log(cf.hist_len.values.astype(float)),
            "S2_hist_popularity": np.array([logpop[D["train_seq"][u] + [D["valid_item"][u]]].mean() for u in D["users"]]),
            "S3_d_entropy": cf.d_entropy.values.astype(float), "S4_d_one_minus_maxp": cf.d_one_minus_maxp.values.astype(float),
            "S5_d_neg_margin": cf.d_neg_margin.values.astype(float),
            "S6_g_gap10_raw": -(L[:, 9] - L[:, 10]), "S7_g_gap10_norm": -(L[:, 9] - L[:, 10]) / span,
            "S8_g_top20_flat": -(L[:, 0] - L[:, 19]) / span}
        mc5 = np.asarray(mc5_of(ds, bb, cf), float); mc20 = cf.u_topk_instability.values.astype(float)
        outs = {s: top50_of(ds, bb, s)[0][:, :10] for s in G5_OUT}
        y = 1 - np.mean([jac(outs[a], outs[b]) for k, a in enumerate(G5_OUT) for b in G5_OUT[k + 1:]], 0)
        p2 = 1 - jac(ids42[:, :10], top50_of(ds, bb, G5_P2)[0][:, :10])
        rk = cf.rank_cf.values.astype(float); rk[~np.isfinite(rk)] = rk[np.isfinite(rk)].max() + 1
        hB = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5; hA = ~hB
        sign = {k: (1.0 if sp(v[hA], y[hA]) >= 0 else -1.0) for k, v in feats.items()}
        oriented = {k: sign[k] * v for k, v in feats.items()}
        rhoA = {k: sp(v[hA], y[hA]) for k, v in oriented.items()}; sstar = max(rhoA, key=rhoA.get)
        X = np.column_stack([feats[k] for k in CHEAP])
        Lm = lgb.LGBMRegressor(**LGB_PARAMS).fit(X[hA], y[hA]); lpred = Lm.predict(X)
        Lm2 = lgb.LGBMRegressor(**LGB_PARAMS).fit(np.column_stack([X, mc5])[hA], y[hA]); l2pred = Lm2.predict(np.column_stack([X, mc5]))
        pred = {"MC5": mc5, "MC20": mc20, "S*": oriented[sstar], "L": lpred, "P2": p2, "L+MC5 (exploratory)": l2pred,
                "log_test_rank (uses label)": np.log(rk), **{k: oriented[k] for k in CHEAP}}
        yb = y[hB]; PB = {k: v[hB] for k, v in pred.items()}; m = len(yb)
        rng = np.random.default_rng(SPLIT_SEED); bd = {"MC5-S*": [], "MC5-L": [], "MC5-P2": []}
        for _ in range(G5_BOOT):
            i = rng.integers(0, m, m); r = {k: sp(PB[k][i], yb[i]) for k in ["MC5", "S*", "L", "P2"]}
            bd["MC5-S*"].append(r["MC5"] - r["S*"]); bd["MC5-L"].append(r["MC5"] - r["L"]); bd["MC5-P2"].append(r["MC5"] - r["P2"])
        row = {"dataset": ds, "backbone": bb, "n_half_B": int(m), "S_star": sstar, "median_dis10": float(np.median(yb))}
        for k, v in PB.items():
            row[f"rho[{k}]"] = sp(v, yb); row[f"auroc[{k}]"] = auroc(v, yb)
        for k, v in bd.items():
            lo, hi = ci(v); row[f"diff[{k}]"] = row[f"rho[{k.split('-')[0]}]"] - row[f"rho[{k.split('-')[1]}]"]
            row[f"diff_lo[{k}]"], row[f"diff_hi[{k}]"] = lo, hi
        row["G5_1"] = bool(row["diff_lo[MC5-S*]"] > 0)
        row["G5_2a"] = bool(row["diff_lo[MC5-L]"] > 0)
        row["G5_2b"] = bool(row["rho[MC5]"] >= 0.9 * row["rho[L]"])
        row["G5_2c"] = bool(row["diff_hi[MC5-L]"] < 0)
        safe_call(lambda o, p: json.dump(o, open(p, "w")), row, cp); rows.append(row)
        print(f"  {ds:26s} {bb:8s} | MC5 {row['rho[MC5]']:.3f} | S* {row['rho[S*]']:.3f} ({sstar}) | L {row['rho[L]']:.3f} | "
              f"P2 {row['rho[P2]']:.3f} | L+MC5 {row['rho[L+MC5 (exploratory)]']:.3f} | MC5-S* {row['diff[MC5-S*]']:+.3f} "
              f"[{row['diff_lo[MC5-S*]']:+.3f}] | MC5-L {row['diff[MC5-L]']:+.3f} [{row['diff_lo[MC5-L]']:+.3f}, {row['diff_hi[MC5-L]']:+.3f}]")
        del cf, ids42, L, outs, X, feats, pred, PB; gc.collect()
    del D; gc.collect()

T = pd.DataFrame(rows); safe_call(T.to_csv, g5("pairs.tsv"), sep="\t", index=False)
cnt = {c: int(T[c].sum()) for c in ["G5_1", "G5_2a", "G5_2b", "G5_2c"]}
G1, G2a, G2b, G2c = (cnt[c] >= 14 for c in ["G5_1", "G5_2a", "G5_2b", "G5_2c"])
if not G1:        framing = "A single cheap signal is as good as MC5: recommend that signal; MC5 not needed"
elif G2a:         framing = "MC5 is the best retraining-free detector tested; beats a learned combination of cheap signals without labels"
elif G2c:         framing = "Learned predictor stronger when retraining labels exist; MC5 is the label-free option (both reported with costs)"
elif G2b:         framing = "MC5 matches a supervised predictor without any retraining labels"
else:             framing = "MC5 beats the best cheap signal but is neither competitive with nor beaten by L in 14 of 20: reported as mixed"
border = {c: v for c, v in cnt.items() if abs(v - 14) <= 1}
cost = pd.DataFrame([
    {"predictor": "MC5", "extra_passes_per_user": 5, "extra_training_runs": 0, "needs_retraining_labels": False},
    {"predictor": "MC20", "extra_passes_per_user": 20, "extra_training_runs": 0, "needs_retraining_labels": False},
    {"predictor": "S1 to S8, S*", "extra_passes_per_user": 0, "extra_training_runs": 0, "needs_retraining_labels": False},
    {"predictor": "L", "extra_passes_per_user": 0, "extra_training_runs": 0, "needs_retraining_labels": True},
    {"predictor": "P2", "extra_passes_per_user": 1, "extra_training_runs": 1, "needs_retraining_labels": False}])
med = {c.replace("rho[", "").rstrip("]"): float(T[c].median()) for c in T.columns if c.startswith("rho[")}
summary = cost.assign(median_rho_over_20_pairs=cost.predictor.map(lambda p: med.get(p, med.get("S*") if p == "S1 to S8, S*" else np.nan)))
safe_call(summary.to_csv, g5("summary.tsv"), sep="\t", index=False)
verdict = {"counts_of_20": cnt, "G5_1": G1, "G5_2a": G2a, "G5_2b": G2b, "G5_2c": G2c, "framing": framing, "borderline": border,
           "median_rho_over_20_pairs": {k: round(v, 4) for k, v in med.items()},
           "S_star_counts": T.S_star.value_counts().to_dict()}
safe_call(lambda o, p: json.dump(o, open(p, "w"), indent=2), verdict, g5("verdict.json"))
print(json.dumps(verdict, indent=2))

fig, ax = plt.subplots(figsize=(14, 4.2)); xx = np.arange(len(T)); w = 0.2
for k, (name, col) in enumerate([("MC5", "#2f5d8a"), ("S*", "#c07a2c"), ("L", "#5a8f4e"), ("P2", "#8a3b6f")]):
    ax.bar(xx + (k - 1.5) * w, T[f"rho[{name}]"], w, color=col, label={"MC5": "MC detector, 5 passes", "S*": "best cheap signal (chosen on half A)",
                                                                    "L": "learned cheap predictor (needs retraining labels)", "P2": "one extra retrain"}[name])
ax.set_xticks(xx); ax.set_xticklabels([f"{d[:12]}/{b}" for d, b in zip(T.dataset, T.backbone)], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("Spearman with Dis@10, seeds 5 to 9 (half B)"); ax.legend(fontsize=7, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(); safe_call(plt.savefig, g5("fig_compare.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
