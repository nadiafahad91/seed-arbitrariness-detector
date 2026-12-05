# ==== Alternative 1, supplementary Gap 3 (EXPLORATORY): how many MC-dropout passes does the detector need? ====
# GPU (T4) for inference only, no training. Start from a fresh session, run the Gate 1b notebook cells 1 to 7, then this cell.
# Needs alt1_top10_*.npy and the tier1 pickles on Drive. Reads and writes only the Drive folder pcr_rec_gate1b.
import json, os, time, gc
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

M_REF    = 42                     # reference model (as the Gate 1 primary analysis)
M_OTHERS = [1, 2, 3, 4]           # outcome seeds (Dis@10, as Gate 1)
M_T      = [1, 2, 3, 5, 10, 20]   # numbers of MC passes; nested prefixes of the same 20 replayed passes
M_BOOT   = 200                 # bootstrap resamples for the CI of rho (exploratory)
def mpath(name): return os.path.join(OUT_DIR, f"alt1x{SFX}_{name}")

def safe_call(fn, *args, tries=6, **kw):
    # Drive drops often in long Colab sessions (Errno 107): remount and retry any Drive read or write
    for k in range(tries):
        try:
            return fn(*args, **kw)
        except (OSError, ValueError) as e:
            print(f"  Drive access failed ({type(e).__name__}), remounting, attempt {k + 1}/{tries}")
            gc.collect(); time.sleep(10)
            try:
                from google.colab import drive
                drive.mount('/content/drive', force_remount=True)
            except Exception as e2:
                print("  remount error:", e2)
    raise RuntimeError(f"Drive access failed {tries} times: {getattr(fn, '__name__', fn)}")
def safe_read(fn, path): return safe_call(fn, path)
def a1top(ds, bb, s): return safe_read(np.load, os.path.join(OUT_DIR, f"alt1{SFX}_top10_{ds}_{bb}_seed{s}.npy"))
def jaccard(a, b):
    inter = (a[:, :, None] == b[:, None, :]).sum((1, 2))
    return inter / (2 * a.shape[1] - inter)
def spearman(x, y): return np.corrcoef(rankdata(x), rankdata(y))[0, 1]
def partial_spearman(x, y, Z):
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    rx, ry = rankdata(x), rankdata(y)
    ex = rx - R @ np.linalg.lstsq(R, rx, rcond=None)[0]; ey = ry - R @ np.linalg.lstsq(R, ry, rcond=None)[0]
    return np.corrcoef(ex, ey)[0, 1]

def instability_by_T(model, D, seed, batch=256):
    # replays the Gate 1b MC passes (same seed, same batch order) and keeps the running Jaccard after each pass
    N, L, res = D["n_items"], D["max_len"], {T: [] for T in M_T}
    torch.manual_seed(seed)
    with torch.no_grad():
        for b in range(0, len(D["users"]), batch):
            hists = [D["train_seq"][u] + [D["valid_item"][u]] for u in D["users"][b:b + batch]]
            x = left_pad(hists, L).to(DEVICE); hmask = history_mask(hists, N)
            model.eval()
            s = model.scores(model(x)[:, -1]).masked_fill(hmask, -1e9)
            topset = torch.zeros_like(s, dtype=torch.bool); topset.scatter_(1, s.topk(20, dim=1).indices, True)
            model.train(); jac = torch.zeros(len(s), device=DEVICE)
            for t in range(1, max(M_T) + 1):
                st = model.scores(model(x)[:, -1]).masked_fill(hmask, -1e9)
                inter = topset.gather(1, st.topk(20, dim=1).indices).sum(1).float(); jac += inter / (40 - inter)
                if t in M_T: res[t].append((1 - jac / t).cpu().numpy())
            model.eval()
    return {T: np.concatenate(v) for T, v in res.items()}

rows = []; t0 = time.time()
for ds in DATASETS:
    D = load_dataset(ds)
    n = len(D["users"]); half_B = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5
    for bb in BACKBONES:
        cache = mpath(f"mcT_{ds}_{bb}_seed{M_REF}.npz")
        if os.path.exists(cache):
            inst = {T: v for T, v in zip(M_T, safe_read(np.load, cache)["inst"])}
        else:
            m = safe_call(load_model, ds, bb, M_REF, D)
            tt = time.time(); inst = instability_by_T(m, D, M_REF); sec = time.time() - tt
            safe_call(np.savez, cache, inst=np.stack([inst[T] for T in M_T])); del m
            print(f"  {ds} / {bb}: 20 passes replayed in {sec / 60:.1f} min ({(time.time() - t0) / 60:.1f} min total)")
        c = safe_read(pd.read_pickle, t1path(ds, bb, M_REF)).reset_index(drop=True)
        replay = float(np.abs(inst[MC_PASSES] - c.u_topk_instability.values).max())   # Gate 1b used MC_PASSES = 20
        lists = {s: a1top(ds, bb, s) for s in M_OTHERS}
        dis = 1 - np.mean([jaccard(lists[i], lists[j]) for k, i in enumerate(M_OTHERS) for j in M_OTHERS[k + 1:]], 0)
        y = dis[half_B]; cb = c.loc[half_B].reset_index(drop=True)
        rank = cb.rank_cf.values.astype(float); rank[~np.isfinite(rank)] = rank[np.isfinite(rank)].max() + 1
        Z = np.column_stack([cb.d_entropy.values.astype(float), np.log(cb.hist_len.values.astype(float)), np.log(rank)])
        lab = (y >= np.quantile(y, 0.8)).astype(int)
        sigs = {f"mc_T{T}": inst[T][half_B] for T in M_T}
        sigs["d_entropy (0 extra passes)"] = cb.d_entropy.values.astype(float)
        for name, x in sigs.items():
            rng = np.random.default_rng(SPLIT_SEED); m_ = len(y)
            bs = [spearman(x[i], y[i]) for i in (rng.integers(0, m_, m_) for _ in range(M_BOOT))]
            rows.append({"dataset": ds, "backbone": bb, "signal": name,
                         "passes": int(name.split("T")[1]) if name.startswith("mc_T") else 0,
                         "rho": spearman(x, y), "rho_lo": float(np.percentile(bs, 2.5)), "rho_hi": float(np.percentile(bs, 97.5)),
                         "partial_rho_given_dentropy_hist_rank": partial_spearman(x, y, Z) if name.startswith("mc_T") else np.nan,
                         "auroc_top20pct": roc_auc_score(lab, x), "replay_max_abs_diff": replay})
        r = pd.DataFrame(rows[-len(sigs):]).set_index("signal").rho
        print(f"{ds:26s} {bb:7s} | rho " + " ".join(f"T{T}={r[f'mc_T{T}']:.3f}" for T in M_T) +
              f" | d_entropy={r['d_entropy (0 extra passes)']:.3f} | replay diff {replay:.1e}")
        del lists, dis, c, cb; gc.collect()
    del D; gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()

res = pd.DataFrame(rows)
mc = res[res.signal.str.startswith("mc_T")]
ref20 = mc[mc.passes == 20].set_index(["dataset", "backbone"]).rho
mc = mc.assign(rho_share_of_T20=lambda d: d.rho.values / ref20.loc[list(zip(d.dataset, d.backbone))].values)
res = res.merge(mc[["dataset", "backbone", "signal", "rho_share_of_T20"]], how="left")
safe_call(res.to_csv, mpath("mcpasses.tsv"), sep="\t", index=False)
summ = mc.groupby("passes").agg(median_rho=("rho", "median"), min_rho=("rho", "min"),
                                median_share_of_T20=("rho_share_of_T20", "median"), min_share_of_T20=("rho_share_of_T20", "min"),
                                median_partial=("partial_rho_given_dentropy_hist_rank", "median"),
                                median_auroc=("auroc_top20pct", "median"))
print("\nSummary over 15 pairs (exploratory):\n", summ.round(3).to_string())
print("max replay difference vs tier1 (should be 0):", res.replay_max_abs_diff.max())

fig, ax = plt.subplots(figsize=(7, 4))
for (ds, bb), d in mc.groupby(["dataset", "backbone"]):
    ax.plot(d.passes, d.rho, marker="o", ms=3, lw=1, alpha=0.8,
            ls={"SASRec": "-", "GRU4Rec": "--", "DAE": ":"}[bb],
            color=dict(zip(DATASETS, ["#2f5d8a", "#c07a2c", "#5a8f4e", "#8a3b6f", "#6b6a66"]))[ds], label=f"{ds}/{bb}")
ax.set_xscale("log"); ax.set_xticks(M_T); ax.set_xticklabels(M_T)
ax.set_xlabel("MC-dropout passes (log scale)"); ax.set_ylabel("Spearman with Dis@10 (half B)")
ax.legend(fontsize=6, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); safe_call(plt.savefig, mpath("fig_mcpasses.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
