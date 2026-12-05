# ==== Alternative 1: does single-model uncertainty flag seed-induced arbitrariness? (pre-registered 19 Nov 2026) ====
# Run after the Gate 1b notebook cells 1 to 7 (configuration, Drive, setup, data, models, Stage-2 helpers, training cell).
# The training cell only prints "done" because every model is already on Drive. GPU (T4) is used for inference only.
# Everything is read from and written to the Drive folder pcr_rec_gate1b. Nothing goes to /content.
import json, os, time
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

A1_SEEDS   = [42, 1, 2, 3, 4]
A1_REF     = 42                       # primary reference seed
A1_PRED    = "u_topk_instability"      # primary predictor (fixed in advance)
A1_SECOND  = [s for s in U_SIGNALS + D_SIGNALS if s != A1_PRED]
A1_BOOT    = 1000
A1_TOPN    = 10
def a1path(name): return os.path.join(OUT_DIR, f"alt1{SFX}_{name}")

# ---------- 1. deterministic top-10 lists per user per seed (resumable) ----------
def top_lists(model, D, batch=256):
    N, L, uids, res = D["n_items"], D["max_len"], D["users"], []
    with torch.no_grad():
        model.eval()
        for b in range(0, len(uids), batch):
            hists = [D["train_seq"][u] + [D["valid_item"][u]] for u in uids[b:b + batch]]   # same history as rank_users
            s = model.scores(model(left_pad(hists, L).to(DEVICE))[:, -1]).masked_fill(history_mask(hists, N), -1e9)
            res.append((s.topk(A1_TOPN, dim=1).indices + 1).int().cpu().numpy())
    return np.concatenate(res)

t0 = time.time()
for ds in DATASETS:
    need = [(bb, s) for bb in BACKBONES for s in A1_SEEDS if not os.path.exists(a1path(f"top10_{ds}_{bb}_seed{s}.npy"))]
    if not need:
        print(f"{ds}: top-10 lists already on Drive"); continue
    D = load_dataset(ds)
    for bb, s in need:
        m = load_model(ds, bb, s, D)
        np.save(a1path(f"top10_{ds}_{bb}_seed{s}.npy"), top_lists(m, D))
        del m
        print(f"  {ds} / {bb} / seed {s}: saved ({(time.time() - t0) / 60:.1f} min)")
    del D
    if DEVICE == "cuda": torch.cuda.empty_cache()

# ---------- 2. analysis on half B ----------
def jaccard(a, b):
    inter = (a[:, :, None] == b[:, None, :]).sum((1, 2))
    return inter / (2 * a.shape[1] - inter)

def dis_at10(lists, seeds):
    pairs = [(i, j) for k, i in enumerate(seeds) for j in seeds[k + 1:]]
    return 1 - np.mean([jaccard(lists[i], lists[j]) for i, j in pairs], axis=0)

def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    return np.corrcoef(rx, ry)[0, 1]

def partial_spearman(x, y, Z):
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - R @ np.linalg.lstsq(R, rx, rcond=None)[0]
    ey = ry - R @ np.linalg.lstsq(R, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0, 1]

def boot_ci(fn, n, rng):
    v = np.array([fn(rng.integers(0, n, n)) for _ in range(A1_BOOT)])
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)

rows, sig_rows, fig_data = [], [], {}
for ds in DATASETS:
    for bb in BACKBONES:
        lists = {s: np.load(a1path(f"top10_{ds}_{bb}_seed{s}.npy")) for s in A1_SEEDS}
        n = len(lists[A1_SEEDS[0]])
        half_B = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5          # Gate 1 split, same user order as tier1 pickles
        for ref in A1_SEEDS:
            cf = pd.read_pickle(t1path(ds, bb, ref)).reset_index(drop=True)
            assert len(cf) == n
            others = [s for s in A1_SEEDS if s != ref]
            dis = dis_at10(lists, others)[half_B]
            c = cf.loc[half_B].reset_index(drop=True)
            rank = c.rank_cf.values.astype(float); rank[~np.isfinite(rank)] = rank[np.isfinite(rank)].max() + 1
            Z = np.column_stack([np.log(c.hist_len.values.astype(float)), np.log(rank)])
            x = c[A1_PRED].values.astype(float); m = len(x)
            rng = np.random.default_rng(SPLIT_SEED)
            rho = spearman(x, dis); lo1, hi1 = boot_ci(lambda i: spearman(x[i], dis[i]), m, rng)
            prho = partial_spearman(x, dis, Z); lo2, hi2 = boot_ci(lambda i: partial_spearman(x[i], dis[i], Z[i]), m, rng)
            lab = (dis >= np.quantile(dis, 0.8)).astype(int)
            au = roc_auc_score(lab, x) if 0 < lab.sum() < m else np.nan
            rows.append({"dataset": ds, "backbone": bb, "ref_seed": ref, "n_half_B": m,
                         "C0_median_dis10": float(np.median(dis)), "mean_dis10": float(dis.mean()),
                         "C1_rho": rho, "C1_lo": lo1, "C1_hi": hi1, "C1_pass": bool(rho >= 0.30 and lo1 > 0),
                         "C2_partial_rho": prho, "C2_lo": lo2, "C2_hi": hi2, "C2_pass": bool(prho >= 0.15 and lo2 > 0),
                         "C4_auroc_top20pct": au})
            if ref == A1_REF:
                fig_data[(ds, bb)] = (x, dis)
                for s in [A1_PRED] + A1_SECOND:
                    xs = c[s].values.astype(float)
                    sig_rows.append({"dataset": ds, "backbone": bb, "signal": s, "rho": spearman(xs, dis),
                                     "partial_rho": partial_spearman(xs, dis, Z)})
            print(f"{ds:26s} {bb:7s} ref {ref:2d} | median Dis@10 {np.median(dis):.3f} | rho {rho:+.3f} [{lo1:+.3f},{hi1:+.3f}] | "
                  f"partial {prho:+.3f} [{lo2:+.3f},{hi2:+.3f}] | AUROC {au:.3f}")

res = pd.DataFrame(rows); res.to_csv(a1path("pairs.tsv"), sep="\t", index=False)
pd.DataFrame(sig_rows).to_csv(a1path("signals.tsv"), sep="\t", index=False)

# ---------- 3. criteria and decision (pre-registered) ----------
cnt = res.groupby("ref_seed")[["C1_pass", "C2_pass"]].sum().astype(int)
c1 = int(cnt.loc[A1_REF, "C1_pass"]); c2 = int(cnt.loc[A1_REF, "C2_pass"])
C1, C2 = c1 >= 10, c2 >= 10
C3 = bool((cnt.C1_pass >= 10).sum() >= 4 and (cnt.C2_pass >= 10).sum() >= 4)
if C1 and C2 and C3: decision = "GO: full analytical paper"
elif C1 and C2:      decision = "FRAGILE: C3 failed, no paper on this alone"
elif C1:             decision = "STOP: signal restates accuracy (C2 failed)"
else:                decision = "STOP: close alternative 1 (C1 failed)"
verdict = {"C1_pairs_ref42": c1, "C1": C1, "C2_pairs_ref42": c2, "C2": C2,
           "C3_counts_by_ref": cnt.reset_index().to_dict("records"), "C3": C3, "decision": decision,
           "C0_median_dis10_ref42": {f"{r.dataset}/{r.backbone}": round(r.C0_median_dis10, 4) for r in res[res.ref_seed == A1_REF].itertuples()}}
json.dump(verdict, open(a1path("verdict.json"), "w"), indent=2, default=str)
print("\nPass counts (of 15 pairs) by reference seed:\n", cnt.to_string())
print(f"C1 (ref 42): {c1}/15 -> {'PASS' if C1 else 'FAIL'} | C2 (ref 42): {c2}/15 -> {'PASS' if C2 else 'FAIL'} | "
      f"C3: {'PASS' if C3 else 'FAIL'}\nDECISION: {decision}")

# ---------- 4. figures ----------
fig, axes = plt.subplots(3, 5, figsize=(16, 9), sharey=False)
for k, (ds, bb) in enumerate([(d, b) for b in BACKBONES for d in DATASETS]):
    ax = axes.flat[k]; x, dis = fig_data[(ds, bb)]
    q = pd.qcut(rankdata(x), 10, labels=False)
    mu = pd.Series(dis).groupby(q).mean()
    ax.plot(mu.index + 1, mu.values, "o-", color="#2f5d8a")
    r = res[(res.dataset == ds) & (res.backbone == bb) & (res.ref_seed == A1_REF)].iloc[0]
    ax.set_title(f"{ds} / {bb}\nrho {r.C1_rho:.2f}, partial {r.C2_partial_rho:.2f}", fontsize=8)
    ax.set_xlabel(f"{A1_PRED} decile (seed 42)", fontsize=7); ax.set_ylabel("mean Dis@10 (seeds 1-4)", fontsize=7)
plt.tight_layout(); plt.savefig(a1path("fig_scatter.png"), dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(6, 3.5))
xx = np.arange(len(cnt)); w = 0.38
ax.bar(xx - w / 2, cnt.C1_pass, w, label="C1 pairs passed", color="#2f5d8a")
ax.bar(xx + w / 2, cnt.C2_pass, w, label="C2 pairs passed", color="#c07a2c")
ax.axhline(10, ls="--", color="#52514e", lw=1, label="threshold (10 of 15)")
ax.set_xticks(xx); ax.set_xticklabels([f"ref {s}" for s in cnt.index]); ax.set_ylim(0, 15); ax.set_ylabel("pairs (of 15)")
ax.legend(fontsize=8, frameon=False); plt.tight_layout(); plt.savefig(a1path("fig_counts.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
