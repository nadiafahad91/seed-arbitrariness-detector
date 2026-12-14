# ==== IJIES second revision, Cell D (pre-registration 08, descriptive): elapsed time of each detector ====
# Run in train_gate3_models.ipynb after its first seven code cells only. T4 GPU runtime. Drive only.
# Uses the saved reference (seed 5) and P2 (seed 6) models of the Section 5.5 setting; trains nothing.
# Times, for all users of each dataset at batch size 256: the serving pass (recommendation and S3 to S8),
# the five dropout passes (MC5), the inference pass of the P2 model plus the list comparison, the percentile
# rank transform of the nine inputs, LightGBM prediction for H, L and H_T, and the fit of H_T.
import json, platform, warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import lightgbm as lgb
from scipy.stats import rankdata
BATCH, REPS, REF, P2S, MC = 256, 3, 5, 6, 5
DS5 = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
BBS = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
CHEAP = ["S1_log_hist_len", "S2_hist_popularity", "S3_d_entropy", "S4_d_one_minus_maxp", "S5_d_neg_margin",
         "S6_g_gap10_raw", "S7_g_gap10_norm", "S8_g_top20_flat"]
FEATS = CHEAP + ["MC5"]
LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, random_state=42, n_jobs=-1, verbose=-1)
def rvp(name): return os.path.join(OUT_DIR, f"rev{SFX}_{name}")
def r2p(name): return os.path.join(OUT_DIR, f"rev2{SFX}_{name}")
def sync():
    if DEVICE == "cuda": torch.cuda.synchronize()
def pct(v): return (rankdata(v) - 0.5) / len(v)
def load_model(ds, bb, s, D):
    m = MODELS[bb](D["n_items"], D["max_len"]).to(DEVICE)
    m.load_state_dict(safe_call(torch.load, g3(f"model_{ds}_{bb}_seed{s}.pt"), map_location=DEVICE)); return m

def run(model, D, with_mc):
    # same operations as rank_pass for the serving pass and the first five dropout passes
    N, L, users = D["n_items"], D["max_len"], D["users"]; torch.manual_seed(REF)
    t_serve = t_mc = 0.0; tops = []
    for b in range(0, len(users), BATCH):
        bu = users[b:b + BATCH]; sync(); t0 = time.perf_counter()
        hists = [D["train_seq"][u] + [D["valid_item"][u]] for u in bu]
        x = left_pad(hists, L).to(DEVICE); hmask = history_mask(hists, N)
        with torch.no_grad():
            model.eval(); s = model.scores(model(x)[:, -1]).masked_fill(hmask, -1e9)
            tv, ti = s.topk(50, dim=1); p = s.softmax(1); top2 = p.topk(2, dim=1).values
            feats = torch.stack([torch.special.entr(p).sum(1), 1 - top2[:, 0], top2[:, 1] - top2[:, 0]], 1).cpu().numpy()
            lg = tv.cpu().numpy(); tops.append(ti[:, :10].cpu().numpy())
            sync(); t1 = time.perf_counter(); t_serve += t1 - t0
            if with_mc:
                topset = torch.zeros(len(bu), N, dtype=torch.bool, device=DEVICE); topset.scatter_(1, ti[:, :20], True)
                model.train(); jac = torch.zeros(len(bu), device=DEVICE)
                for t in range(MC):
                    st = model.scores(model(x)[:, -1]).masked_fill(hmask, -1e9)
                    inter = topset.gather(1, st.topk(20, dim=1).indices).sum(1).float(); jac += inter / (40 - inter)
                model.eval(); _ = (1 - jac / MC).cpu().numpy(); sync(); t_mc += time.perf_counter() - t1
    return t_serve, t_mc, np.concatenate(tops)

def compare(a, b, chunk=20000):
    o = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]; c = (x[:, :, None] == y[:, None, :]).sum((1, 2)); o[i:i + chunk] = 1 - c / (20 - c)
    return o
def _read_npz(p):
    with np.load(p) as z: return {k: z[k].copy() for k in z.files}
def feat_file(ds, bb): return safe_call(_read_npz, rvp(f"feat_B_{ds}_{bb}.npz"))

fp = r2p("timing.tsv"); rows = []
if exists(fp): rows = safe_call(pd.read_csv, fp, sep="\t").to_dict("records")
done = {(r["dataset"], r["backbone"]) for r in rows}
gpu = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
set_determinism(False)
for ds in DS5:
    if all((ds, bb) in done for bb in BBS): continue
    D = load_dataset(ds); n = len(D["users"])
    for bb in BBS:
        if (ds, bb) in done: continue
        ref, p2m = load_model(ds, bb, REF, D), load_model(ds, bb, P2S, D)
        run(ref, {**D, "users": D["users"][:BATCH]}, True)                     # warm-up
        R = {"serve": [], "mc5": [], "p2_pass": [], "p2_compare": []}
        for _ in range(REPS):
            ts, tm, top_ref = run(ref, D, True); R["serve"].append(ts); R["mc5"].append(tm)
            tp, _, top_p2 = run(p2m, D, False); R["p2_pass"].append(tp)
            t0 = time.perf_counter(); compare(top_ref, top_p2); R["p2_compare"].append(time.perf_counter() - t0)
        # CPU side: rank transform and LightGBM, on the stored inputs of this pair
        F = feat_file(ds, bb); hB = F["half_B"].astype(bool); hA = ~hB
        X = np.column_stack([F[k] for k in FEATS]); Xc = np.column_stack([F[k] for k in CHEAP])
        Hm = lgb.LGBMRegressor(**LGB).fit(X[hA], F["y"][hA]); Lm = lgb.LGBMRegressor(**LGB).fit(Xc[hA], F["y"][hA])
        rng = np.random.default_rng(42); Xs, ys = [], []
        for src in DS5:
            if src == ds: continue
            G = feat_file(src, bb); idx = rng.choice(len(G["y"]), min(len(G["y"]), 50000), replace=False)
            Xs.append(np.column_stack([pct(G[k]) for k in FEATS])[idx]); ys.append(pct(G["y"])[idx])
        t0 = time.perf_counter(); HTm = lgb.LGBMRegressor(**LGB).fit(np.vstack(Xs), np.concatenate(ys)); t_fit_ht = time.perf_counter() - t0
        C = {"rank": [], "pred_H": [], "pred_L": [], "pred_HT": []}
        for _ in range(REPS):
            t0 = time.perf_counter(); Xr = np.column_stack([pct(X[:, j]) for j in range(X.shape[1])]); C["rank"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); Hm.predict(X); C["pred_H"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); Lm.predict(Xc); C["pred_L"].append(time.perf_counter() - t0)
            t0 = time.perf_counter(); HTm.predict(Xr); C["pred_HT"].append(time.perf_counter() - t0)
        meta = safe_call(lambda q: json.load(open(q)), g3(f"meta_{ds}_{bb}_seed{P2S}.json"))
        row = {"dataset": ds, "backbone": bb, "users": n, "batch": BATCH, "gpu": gpu, "cpu_threads": os.cpu_count(),
               "torch": torch.__version__, "lightgbm": lgb.__version__,
               **{f"s_{k}": float(np.median(v)) for k, v in {**R, **C}.items()}, "s_fit_HT": t_fit_ht,
               "min_train_P2_model": float(meta["minutes"])}
        rows.append(row); safe_call(pd.DataFrame(rows).to_csv, fp, sep="\t", index=False)
        print(f"{ds:26s} {bb:8s} n={n:6d} | serve {row['s_serve']:.1f}s  MC5 +{row['s_mc5']:.1f}s  P2 pass {row['s_p2_pass']:.1f}s "
              f"(+train {row['min_train_P2_model']:.1f} min) | rank {row['s_rank']:.2f}s  H {row['s_pred_H']:.2f}s  HT {row['s_pred_HT']:.2f}s  fit HT {t_fit_ht:.0f}s")
        del ref, p2m; torch.cuda.empty_cache()
    del D; gc.collect()
print("Upload: rev2_timing.tsv")
