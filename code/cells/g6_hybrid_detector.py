# ==== Gate 6 (pre-registered 23 Nov 2026): hybrid detector, fresh reference (Part 1) and cross-dataset transfer (Part 2) ====
# Run in the Gate 3 notebook (pcr_rec_gate3.ipynb) after its first 7 code cells only. CPU runtime is enough.
# Resumable: per-pair features and results are cached on Drive (gate6_feat_*.npz, gate6_cache_*.json). Drive only.
import lightgbm as lgb
from scipy.stats import rankdata
import matplotlib.pyplot as plt

G6_BB = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
G6_REF, G6_P2, G6_OUT = 5, 6, [42, 1, 2, 3, 4]
G6_BOOT, G6_CAP = 1000, 50000
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
FEATS = CHEAP + ["MC5"]
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
OLD_BB, OLD_SEEDS = ["SASRec", "GRU4Rec", "DAE"], [42, 1, 2, 3, 4]
def g6(name): return os.path.join(OUT_DIR, f"gate6{SFX}_{name}")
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
def pct(v): return (rankdata(v) - 0.5) / len(v)
def boot_diffs(pairs, y, m):
    rng = np.random.default_rng(SPLIT_SEED); out_ = {k: [] for k in pairs}
    for _ in range(G6_BOOT):
        i = rng.integers(0, m, m); cache = {}
        for k, (a, b) in pairs.items():
            for nm, v in ((id(a), a), (id(b), b)):
                if nm not in cache: cache[nm] = sp(v[i], y[i])
            out_[k].append(cache[id(a)] - cache[id(b)])
    return {k: ci(v) for k, v in out_.items()}

# ---------------- features per pair (reference seed 5), cached ----------------
def features(ds, bb, D):
    fp = g6(f"feat_{ds}_{bb}.npz")
    if exists(fp):
        def rd(q):
            with np.load(q) as z: return {k: z[k].copy() for k in z.files}
        return safe_call(rd, fp)
    cf = tier1_of(ds, bb, G6_REF); n = len(cf)
    assert n == len(D["users"]), "user order mismatch"
    if "user" in cf.columns: assert list(cf.user.values[:5]) == list(D["users"][:5]), "user order mismatch"
    ids, L = top50_of(ds, bb, G6_REF); span = np.maximum(L[:, 0] - L[:, 49], 1e-12); logpop = np.log1p(D["pop"].astype(float))
    F = {"S1_log_hist_len": np.log(cf.hist_len.values.astype(float)),
         "S2_hist_popularity": np.array([logpop[D["train_seq"][u] + [D["valid_item"][u]]].mean() for u in D["users"]]),
         "S3_d_entropy": cf.d_entropy.values.astype(float), "S4_d_one_minus_maxp": cf.d_one_minus_maxp.values.astype(float),
         "S5_d_neg_margin": cf.d_neg_margin.values.astype(float),
         "S6_g_gap10_raw": -(L[:, 9] - L[:, 10]), "S7_g_gap10_norm": -(L[:, 9] - L[:, 10]) / span,
         "S8_g_top20_flat": -(L[:, 0] - L[:, 19]) / span, "MC5": cf.u_topk_instability_T5.values.astype(float)}
    outs = {s: top50_of(ds, bb, s)[0][:, :10] for s in G6_OUT}
    F["y"] = 1 - np.mean([jac(outs[a], outs[b]) for k, a in enumerate(G6_OUT) for b in G6_OUT[k + 1:]], 0)
    F["P2"] = 1 - jac(ids[:, :10], top50_of(ds, bb, G6_P2)[0][:, :10])
    F["half_B"] = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5
    safe_call(np.savez, fp, **F)
    return F

# ---------------- Part 1: within dataset ----------------
P1 = []
for ds in DATASETS:
    need = [bb for bb in G6_BB if not exists(g6(f"feat_{ds}_{bb}.npz")) or not exists(g6(f"cache_p1_{ds}_{bb}.json"))]
    D = load_dataset(ds) if need else None
    for bb in G6_BB:
        cp = g6(f"cache_p1_{ds}_{bb}.json")
        if exists(cp):
            P1.append(safe_call(lambda p: json.load(open(p)), cp)); print(f"  P1 {ds:26s} {bb:8s} | cached"); continue
        F = features(ds, bb, D); hB = F["half_B"].astype(bool); hA = ~hB; y = F["y"]
        X = np.column_stack([F[k] for k in FEATS]); Xc = np.column_stack([F[k] for k in CHEAP])
        H = lgb.LGBMRegressor(**LGB_PARAMS).fit(X[hA], y[hA]).predict(X[hB])
        Lp = lgb.LGBMRegressor(**LGB_PARAMS).fit(Xc[hA], y[hA]).predict(Xc[hB])
        yb, mc5, p2 = y[hB], F["MC5"][hB], F["P2"][hB]; m = len(yb)
        d = boot_diffs({"H-MC5": (H, mc5), "H-L": (H, Lp), "H-P2": (H, p2)}, yb, m)
        r = {"H": sp(H, yb), "MC5": sp(mc5, yb), "L": sp(Lp, yb), "P2": sp(p2, yb)}
        row = {"dataset": ds, "backbone": bb, "n_half_B": int(m), **{f"rho[{k}]": v for k, v in r.items()}}
        for k, (lo, hi) in d.items():
            a, b = k.split("-"); row[f"diff[{k}]"] = r[a] - r[b]; row[f"diff_lo[{k}]"], row[f"diff_hi[{k}]"] = lo, hi
        row["G6_1"], row["G6_2"], row["G6_3"] = (bool(row[f"diff_lo[{k}]"] > 0) for k in ["H-MC5", "H-L", "H-P2"])
        safe_call(lambda o, p: json.dump(o, open(p, "w")), row, cp); P1.append(row)
        print(f"  P1 {ds:26s} {bb:8s} | H {r['H']:.3f} | MC5 {r['MC5']:.3f} | L {r['L']:.3f} | P2 {r['P2']:.3f} | "
              f"H-MC5 [{row['diff_lo[H-MC5]']:+.3f}] H-L [{row['diff_lo[H-L]']:+.3f}] H-P2 [{row['diff_lo[H-P2]']:+.3f}]")
        del F, X, Xc; gc.collect()
    del D; gc.collect()
P1 = pd.DataFrame(P1); safe_call(P1.to_csv, g6("part1.tsv"), sep="\t", index=False)

# ---------------- Part 2: leave one dataset out (percentile features and target) ----------------
def load_feat(ds, bb):
    def rd(q):
        with np.load(q) as z: return {k: z[k].copy() for k in z.files}
    return safe_call(rd, g6(f"feat_{ds}_{bb}.npz"))
P2rows = []
for bb in G6_BB:
    allF = {ds: load_feat(ds, bb) for ds in DATASETS}
    PF = {ds: {k: pct(F[k]) for k in FEATS + ["y"]} for ds, F in allF.items()}
    for held in DATASETS:
        cp = g6(f"cache_p2_{held}_{bb}.json")
        if exists(cp):
            P2rows.append(safe_call(lambda p: json.load(open(p)), cp)); print(f"  P2 {held:26s} {bb:8s} | cached"); continue
        rng = np.random.default_rng(SPLIT_SEED); Xs, ys = [], []
        for ds in DATASETS:
            if ds == held: continue
            n = len(PF[ds]["y"]); idx = rng.choice(n, min(n, G6_CAP), replace=False)
            Xs.append(np.column_stack([PF[ds][k][idx] for k in FEATS])); ys.append(PF[ds]["y"][idx])
        Xs, ys = np.vstack(Xs), np.concatenate(ys)
        s2_sign = 1.0 if sp(Xs[:, FEATS.index("S2_hist_popularity")], ys) >= 0 else -1.0   # orientation from source datasets only
        Hm = lgb.LGBMRegressor(**LGB_PARAMS).fit(Xs, ys)
        Fh, hB = allF[held], allF[held]["half_B"].astype(bool)
        Xt = np.column_stack([PF[held][k] for k in FEATS])[hB]
        HT = Hm.predict(Xt); yb = Fh["y"][hB]; mc5 = Fh["MC5"][hB]; s2 = s2_sign * Fh["S2_hist_popularity"][hB]; p2 = Fh["P2"][hB]
        m = len(yb); d = boot_diffs({"HT-MC5": (HT, mc5), "HT-S2": (HT, s2)}, yb, m)
        r = {"HT": sp(HT, yb), "MC5": sp(mc5, yb), "S2": sp(s2, yb), "P2": sp(p2, yb)}
        row = {"held_out": held, "backbone": bb, "n_half_B": int(m), "train_rows": int(len(ys)), **{f"rho[{k}]": v for k, v in r.items()}}
        for k, (lo, hi) in d.items():
            a, b = k.split("-"); row[f"diff[{k}]"] = r[a] - r[b]; row[f"diff_lo[{k}]"], row[f"diff_hi[{k}]"] = lo, hi
        row["G6_4"] = bool(row["diff_lo[HT-MC5]"] > 0); row["G6_5"] = bool(row["diff_lo[HT-S2]"] > 0)
        row["G6_6"] = bool(r["HT"] >= r["P2"])
        safe_call(lambda o, p: json.dump(o, open(p, "w")), row, cp); P2rows.append(row)
        print(f"  P2 {held:26s} {bb:8s} | H_T {r['HT']:.3f} | MC5 {r['MC5']:.3f} | S2 {r['S2']:.3f} | P2 {r['P2']:.3f} | "
              f"HT-MC5 [{row['diff_lo[HT-MC5]']:+.3f}] HT-S2 [{row['diff_lo[HT-S2]']:+.3f}]")
    del allF, PF; gc.collect()
P2T = pd.DataFrame(P2rows); safe_call(P2T.to_csv, g6("part2.tsv"), sep="\t", index=False)

# ---------------- criteria and framing (pre-registered) ----------------
c = {"G6_1": int(P1.G6_1.sum()), "G6_2": int(P1.G6_2.sum()), "G6_3": int(P1.G6_3.sum()),
     "G6_4": int(P2T.G6_4.sum()), "G6_5": int(P2T.G6_5.sum()), "G6_6": int(P2T.G6_6.sum())}
ok = {k: v >= 14 for k, v in c.items()}
part1, part2 = ok["G6_1"] and ok["G6_2"], ok["G6_4"] and ok["G6_5"]
if part1 and part2: framing = "Transferable hybrid detector proposed: label-free on a new dataset, beats MC5 and the cheap signals"
elif part1:         framing = "Hybrid detector proposed where retraining labels exist; on a new dataset without labels, MC20 or MC5 is recommended"
else:               framing = "Gate 5 hybrid result did not replicate: Gate 5 framing kept; Gate 6 reported as a failed confirmation"
extra = []
if part1 and part2:
    extra.append("beats one extra retrain within dataset" if ok["G6_3"] else "does not beat one extra retrain within dataset")
    extra.append("matches or beats one extra retrain after transfer" if ok["G6_6"] else "below one extra retrain after transfer")
verdict = {"counts_of_20": c, "pass": ok, "part1": part1, "part2": part2, "framing": framing, "qualifiers": extra,
           "borderline": {k: v for k, v in c.items() if abs(v - 14) <= 1},
           "median_rho_part1": {k.strip("rho[]"): round(float(P1[k].median()), 4) for k in P1.columns if k.startswith("rho[")},
           "median_rho_part2": {k.strip("rho[]"): round(float(P2T[k].median()), 4) for k in P2T.columns if k.startswith("rho[")}}
safe_call(lambda o, p: json.dump(o, open(p, "w"), indent=2), verdict, g6("verdict.json"))
print(json.dumps(verdict, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.2), sharey=True)
for ax, T, keys, title, lab in [(axes[0], P1, ["H", "MC5", "L", "P2"], "Part 1: within dataset (reference seed 5)", "dataset"),
                                (axes[1], P2T, ["HT", "MC5", "S2", "P2"], "Part 2: transfer to an unseen dataset", "held_out")]:
    xx = np.arange(len(T)); w = 0.2
    for k, (key, col) in enumerate(zip(keys, ["#2f5d8a", "#c07a2c", "#5a8f4e", "#8a3b6f"])):
        ax.bar(xx + (k - 1.5) * w, T[f"rho[{key}]"], w, color=col, label=key)
    ax.set_xticks(xx); ax.set_xticklabels([f"{d[:10]}/{b}" for d, b in zip(T[lab], T.backbone)], rotation=60, ha="right", fontsize=6)
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7, frameon=False, ncol=4)
axes[0].set_ylabel("Spearman with Dis@10, seeds 42 and 1 to 4 (half B)")
plt.tight_layout(); safe_call(plt.savefig, g6("fig.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
