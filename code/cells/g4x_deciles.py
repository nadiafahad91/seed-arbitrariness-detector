# ==== Gate 4, exploratory follow-up (decided after seeing Gate 4): where does ensembling reduce arbitrariness? ====
# CPU only, standalone: paste into a fresh Colab session and run on its own. Reads only the Drive folder pcr_rec_gate1b.
# Question: do the users the detector flags stay unstable even under the 3-model ensemble?
import os, json, time, gc
import numpy as np, pandas as pd
from scipy.stats import rankdata
import matplotlib.pyplot as plt
from google.colab import drive
drive.mount('/content/drive')

OUT_DIR = "/content/drive/MyDrive/pcr_rec_gate1b"
SFX = ""
DATASETS = ["ML-1M", "Video_Games", "Musical_Instruments", "Industrial_and_Scientific", "Baby_Products"]
BBS = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
DEPLOY = {"X": [42, 1, 2], "Y": [3, 4, 5], "Z": [6, 7, 8]}
OLD_BB, OLD_SEEDS, SPLIT_SEED = ["SASRec", "GRU4Rec", "DAE"], [42, 1, 2, 3, 4], 42

def P(prefix, name): return os.path.join(OUT_DIR, f"{prefix}{SFX}_{name}")
def safe_call(fn, *a, tries=6, **kw):
    for k in range(tries):
        try: return fn(*a, **kw)
        except (OSError, ValueError, EOFError) as e:
            print(f"  Drive access failed ({type(e).__name__}), remounting, attempt {k + 1}/{tries}"); gc.collect(); time.sleep(10)
            try: drive.mount('/content/drive', force_remount=True)
            except Exception as e2: print("  remount error:", e2)
    raise RuntimeError("Drive access failed repeatedly")
def is_old(bb, s): return bb in OLD_BB and s in OLD_SEEDS
def tier1(ds, bb, s):
    p = P("gate1b", f"tier1_{ds}_{bb}_seed{s}.pkl") if is_old(bb, s) else P("gate3", f"tier1_{ds}_{bb}_seed{s}.pkl")
    return safe_call(pd.read_pickle, p).reset_index(drop=True)
def top10(ds, bb, s):
    p = P("alt1g2", f"top50_{ds}_{bb}_seed{s}.npz") if is_old(bb, s) else P("gate3", f"top50_{ds}_{bb}_seed{s}.npz")
    def rd(q):
        with np.load(q) as z: return z["ids"][:, :10].astype(np.int32).copy()
    return safe_call(rd, p)
def jac(a, b, chunk=20000):
    o = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]; inter = (x[:, :, None] == y[:, None, :]).sum((1, 2)); o[i:i + chunk] = inter / (20 - inter)
    return o
def dis3(L):
    k = list(L); return 1 - np.mean([jac(L[a], L[b]) for n, a in enumerate(k) for b in k[n + 1:]], 0)
def spearman(x, y): return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])

rows, summ = [], []
for ds in DATASETS:
    for bb in BBS:
        base = {k: v[0] for k, v in DEPLOY.items()}
        cf = {k: tier1(ds, bb, base[k]) for k in DEPLOY}
        n = len(cf["X"]); hB = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5
        single = {k: top10(ds, bb, base[k])[hB] for k in DEPLOY}
        ens = {k: safe_call(np.load, P("gate4", f"ens_{ds}_{bb}_{k}.npy"))[hB] for k in DEPLOY}
        d_s, d_e = dis3(single), dis3(ens); red = d_s - d_e
        det = np.mean([rankdata(cf[k].u_topk_instability.values[hB]) for k in DEPLOY], 0)   # mean rank of the three base detectors
        dec = np.minimum((rankdata(det, "ordinal") - 1) * 10 // len(det), 9).astype(int) + 1
        for q in range(1, 11):
            m = dec == q
            rows.append({"dataset": ds, "backbone": bb, "decile": q, "n": int(m.sum()), "dis_single": float(d_s[m].mean()),
                         "dis_ensemble": float(d_e[m].mean()), "reduction": float(red[m].mean()),
                         "relative_reduction": float(red[m].mean() / d_s[m].mean()) if d_s[m].mean() > 0 else np.nan})
        top = dec == 10; bot = dec == 1
        summ.append({"dataset": ds, "backbone": bb, "rho_detector_reduction": spearman(det, red),
                     "rho_detector_dis_ensemble": spearman(det, d_e),
                     "reduction_top_decile": float(red[top].mean()), "reduction_bottom_decile": float(red[bot].mean()),
                     "dis_ensemble_top_decile": float(d_e[top].mean()), "dis_single_bottom_decile": float(d_s[bot].mean()),
                     "relative_reduction_top": float(red[top].mean() / d_s[top].mean()),
                     "relative_reduction_bottom": float(red[bot].mean() / d_s[bot].mean())})
        s = summ[-1]
        print(f"{ds:26s} {bb:8s} | rho(det, reduction) {s['rho_detector_reduction']:+.3f} | reduction top {s['reduction_top_decile']:.3f} "
              f"bottom {s['reduction_bottom_decile']:.3f} | Dis under ensemble, top decile {s['dis_ensemble_top_decile']:.3f} "
              f"vs single-model bottom decile {s['dis_single_bottom_decile']:.3f}")
        del single, ens, cf; gc.collect()

R, S = pd.DataFrame(rows), pd.DataFrame(summ)
safe_call(R.to_csv, P("gate4x", "deciles.tsv"), sep="\t", index=False)
safe_call(S.to_csv, P("gate4x", "summary.tsv"), sep="\t", index=False)
print("\nmedian over 20 pairs:\n", S.drop(columns=["dataset", "backbone"]).median().round(3).to_string())

colors = dict(zip(DATASETS, ["#2f5d8a", "#c07a2c", "#5a8f4e", "#8a3b6f", "#6b6a66"]))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for (ds, bb), d in R.groupby(["dataset", "backbone"]):
    kw = dict(color=colors[ds], lw=1, alpha=0.8, ls={"SASRec": "-", "GRU4Rec": "--", "DAE": ":", "BERT4Rec": "-."}[bb])
    axes[0].plot(d.decile, d.dis_single, marker="o", ms=2, **kw); axes[0].plot(d.decile, d.dis_ensemble, marker="s", ms=2, **{**kw, "alpha": 0.4})
    axes[1].plot(d.decile, d.reduction, marker="o", ms=2, label=f"{ds}/{bb}", **kw)
axes[0].set_title("Dis@10: single model (dark) and 3-model ensemble (light)", fontsize=9)
axes[1].set_title("reduction in Dis@10 from ensembling", fontsize=9)
for ax in axes: ax.set_xlabel("detector decile (1 = most stable predicted)", fontsize=8); ax.set_xticks(range(1, 11))
axes[0].set_ylabel("mean Dis@10 (half B)"); axes[1].legend(fontsize=5.5, frameon=False, ncol=2)
plt.tight_layout(); safe_call(plt.savefig, P("gate4x", "fig_deciles.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
