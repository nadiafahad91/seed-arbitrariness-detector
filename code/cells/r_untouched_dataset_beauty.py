# ==== IJIES revision, Cell B (pre-registered 5 Dec 2026, R7): untouched cohort on a sixth dataset ====
# Run in the Gate 3 notebook (pcr_rec_gate3.ipynb) after its first 7 code cells only. T4 GPU runtime.
# Dataset: Amazon Beauty, 2014 release, 5-core (never used before). 4 backbones x 7 seeds = 28 models.
# Resumable: a model whose weights are on Drive is not trained again. Drive only.
import urllib.request
import lightgbm as lgb
from scipy.stats import rankdata

BEAUTY = "Beauty2014"
BEAUTY_URL = "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz"
R7_BB = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
R7_REF, R7_P2, R7_OUT = 5, 6, [42, 1, 2, 3, 4]
ORIG = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
FEATS = CHEAP + ["MC5"]
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
CAP, BOOT = 50000, 1000
def rv(name): return os.path.join(OUT_DIR, f"rev{SFX}_{name}")

# ---------------- loader: same last-two-out split as ML-1M ----------------
def load_beauty():
    fn = "reviews_Beauty_5.json.gz"
    if not os.path.exists(fn): urllib.request.urlretrieve(BEAUTY_URL, fn)
    r = pd.read_json(fn, lines=True, compression="gzip")[["reviewerID", "asin", "unixReviewTime"]]
    r.columns = ["user_id", "parent_asin", "timestamp"]
    r = r.drop_duplicates(["user_id", "parent_asin", "timestamp"]).sort_values(["user_id", "timestamp"], kind="stable")
    k = r.groupby("user_id").cumcount(ascending=False)
    return r[k >= 2], r[k == 1], r[k == 0]
_orig_load_amazon = load_amazon
def load_amazon(category):                      # load_dataset looks this name up at call time
    return load_beauty() if category == BEAUTY else _orig_load_amazon(category)

# ---------------- train the 28 models ----------------
jobs = [(bb, s) for bb in R7_BB for s in [R7_REF, R7_P2] + R7_OUT]
todo = [j for j in jobs if not exists(g3(f"model_{BEAUTY}_{j[0]}_seed{j[1]}.pt"))]
print(f"R7: {len(jobs) - len(todo)} of {len(jobs)} models already on Drive, {len(todo)} to train")
set_determinism(False)
D = load_dataset(BEAUTY)
t_all = time.time()
for bb, s in todo:
    print(f"--- {BEAUTY} / {bb} / seed {s}  ({(time.time() - t_all) / 60:.0f} min elapsed)")
    fit_rank_save(D, BEAUTY, bb, s, tag=f"{BEAUTY}_{bb}_seed{s}", rank_seed=s, with_mc=(s == R7_REF))

# ---------------- helpers ----------------
def t1(bb, s): return safe_call(pd.read_pickle, g3(f"tier1_{BEAUTY}_{bb}_seed{s}.pkl")).reset_index(drop=True)
def t50(bb, s):
    def rd(q):
        with np.load(q) as z: return z["ids"].astype(np.int32).copy(), z["logit"].astype(np.float64).copy()
    return safe_call(rd, g3(f"top50_{BEAUTY}_{bb}_seed{s}.npz"))
def jac(a, b, chunk=20000):
    o = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]; c = (x[:, :, None] == y[:, None, :]).sum((1, 2)); o[i:i + chunk] = c / (20 - c)
    return o
def sp(x, y):
    r = np.corrcoef(rankdata(x), rankdata(y))[0, 1]; return float(r) if np.isfinite(r) else np.nan
def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
def pct(v): return (rankdata(v) - 0.5) / len(v)
def pct_against(ref, v):
    r = np.sort(ref); return (np.searchsorted(r, v, "left") + np.searchsorted(r, v, "right")) / 2 / len(r)
def boot_rho_diffs(pr, yb, comps, m):
    rng = np.random.default_rng(SPLIT_SEED); need = sorted({k for ab in comps.values() for k in ab}); out = {c: [] for c in comps}
    for _ in range(BOOT):
        i = rng.integers(0, m, m); ry = rankdata(yb[i]); rho = {k: np.corrcoef(rankdata(pr[k][i]), ry)[0, 1] for k in need}
        for c, (a, b) in comps.items(): out[c].append(rho[a] - rho[b])
    return {c: ci(v) for c, v in out.items()}
def ndcg10(r): r = np.asarray(r, float); return float(np.where(r <= 10, 1 / np.log2(r + 1), 0).mean())

# ---------------- frozen transferred detector: trained on the five original datasets (Gate 6 recipe) ----------------
def orig_feat(ds, bb):
    def rd(q):
        with np.load(q) as z: return {k: z[k].copy() for k in z.files}
    return safe_call(rd, os.path.join(OUT_DIR, f"gate6{SFX}_feat_{ds}_{bb}.npz"))

logpop = np.log1p(D["pop"].astype(float)); rows = []
for bb in R7_BB:
    cf = t1(bb, R7_REF); n = len(cf); assert n == len(D["users"]), "user order mismatch"
    ids, L = t50(bb, R7_REF); span = np.maximum(L[:, 0] - L[:, 49], 1e-12)
    F = {"S1_log_hist_len": np.log(cf.hist_len.values.astype(float)),
         "S2_hist_popularity": np.array([logpop[D["train_seq"][u] + [D["valid_item"][u]]].mean() for u in D["users"]]),
         "S3_d_entropy": cf.d_entropy.values.astype(float), "S4_d_one_minus_maxp": cf.d_one_minus_maxp.values.astype(float),
         "S5_d_neg_margin": cf.d_neg_margin.values.astype(float),
         "S6_g_gap10_raw": -(L[:, 9] - L[:, 10]), "S7_g_gap10_norm": -(L[:, 9] - L[:, 10]) / span,
         "S8_g_top20_flat": -(L[:, 0] - L[:, 19]) / span, "MC5": cf.u_topk_instability_T5.values.astype(float)}
    outs = {s: t50(bb, s)[0][:, :10] for s in R7_OUT}
    y = 1 - np.mean([jac(outs[a], outs[b]) for k, a in enumerate(R7_OUT) for b in R7_OUT[k + 1:]], 0)
    p2 = 1 - jac(ids[:, :10], t50(bb, R7_P2)[0][:, :10])
    hB = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5; hA = ~hB; yb = y[hB]; m = len(yb)
    X = np.column_stack([F[k] for k in FEATS]); Xc = np.column_stack([F[k] for k in CHEAP])
    # transferred model, frozen: sources = five original datasets, same backbone, reference 5 features
    rng = np.random.default_rng(SPLIT_SEED); Xs, ys = [], []
    for ds in ORIG:
        G = orig_feat(ds, bb); nn_ = len(G["y"]); idx = rng.choice(nn_, min(nn_, CAP), replace=False)
        Xs.append(np.column_stack([pct(G[k]) for k in FEATS])[idx]); ys.append(pct(G["y"])[idx])
    Xs, ys = np.vstack(Xs), np.concatenate(ys)
    s2_sign = 1.0 if sp(Xs[:, FEATS.index("S2_hist_popularity")], ys) >= 0 else -1.0
    HTm = lgb.LGBMRegressor(**LGB).fit(Xs, ys)
    pr = {"H": lgb.LGBMRegressor(**LGB).fit(X[hA], y[hA]).predict(X[hB]),
          "L": lgb.LGBMRegressor(**LGB).fit(Xc[hA], y[hA]).predict(Xc[hB]),
          "MC5": F["MC5"][hB], "P2": p2[hB], "S2": s2_sign * F["S2_hist_popularity"][hB],
          "HT": HTm.predict(np.column_stack([pct(F[k]) for k in FEATS])[hB]),
          "HT_fixed": HTm.predict(np.column_stack([pct_against(F[k][hA], F[k][hB]) for k in FEATS]))}
    comps = {"H-MC5": ("H", "MC5"), "H-L": ("H", "L"), "H-P2": ("H", "P2"), "HT-MC5": ("HT", "MC5"), "HTf-MC5": ("HT_fixed", "MC5")}
    d = boot_rho_diffs(pr, yb, comps, m)
    nd = {s: ndcg10(t1(bb, s).rank_cf.values) for s in [R7_REF, R7_P2] + R7_OUT}
    row = {"dataset": BEAUTY, "backbone": bb, "users": n, "n_half_B": m, "median_dis10": float(np.median(y)),
           **{f"rho[{k}]": sp(v, yb) for k, v in pr.items()}, **{f"ndcg10_seed{s}": v for s, v in nd.items()}}
    for c, (lo, hi) in d.items():
        a, b = comps[c]; row[f"diff[{c}]"] = row[f"rho[{a}]"] - row[f"rho[{b}]"]; row[f"lo[{c}]"], row[f"hi[{c}]"] = lo, hi
    rows.append(row)
    print(f"  {bb:8s} | median Dis@10 {row['median_dis10']:.3f} | H {row['rho[H]']:.3f} MC5 {row['rho[MC5]']:.3f} L {row['rho[L]']:.3f} "
          f"P2 {row['rho[P2]']:.3f} HT {row['rho[HT]']:.3f} HT_fixed {row['rho[HT_fixed]']:.3f} | "
          f"H-MC5 [{row['lo[H-MC5]']:+.3f}] HT-MC5 [{row['lo[HT-MC5]']:+.3f}] | NDCG@10 {min(nd.values()):.4f} to {max(nd.values()):.4f}")
T = pd.DataFrame(rows); safe_call(T.to_csv, rv("beauty.tsv"), sep="\t", index=False)
cnt = {c: int((T[f"lo[{c}]"] > 0).sum()) for c in ["H-MC5", "H-L", "H-P2", "HT-MC5", "HTf-MC5"]}
verdict = {"backbones": len(T), "counts_CI_above_0": cnt,
           "confirmed": bool(cnt["H-MC5"] >= 3 and cnt["HT-MC5"] >= 3),
           "median_rho": {k: round(float(T[f"rho[{k}]"].median()), 4) for k in ["H", "L", "MC5", "P2", "S2", "HT", "HT_fixed"]},
           "median_dis10_by_backbone": dict(zip(T.backbone, T.median_dis10.round(4)))}
safe_call(lambda o, p: json.dump(o, open(p, "w"), indent=2), verdict, rv("beauty_verdict.json"))
print(json.dumps(verdict, indent=2)); print("outputs ->", OUT_DIR, "(rev_beauty.tsv, rev_beauty_verdict.json)")
