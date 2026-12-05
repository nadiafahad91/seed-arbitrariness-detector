# ==== Alternative 1, supplementary analyses (EXPLORATORY, not pre-registered; reported as such) ====
# Gap 1: model calibration (are the 75 models reasonable?) ; Gap 2: what arbitrariness means for users and items.
# CPU only. Start from a fresh session (Runtime > Restart session) to free RAM. Run after the Gate 1b notebook cells 1 to 7 and after the alternative-1 Gate 1 and Gate 2 cells
# (needs alt1_top10_*.npy and the tier1 pickles on Drive). Reads and writes only the Drive folder pcr_rec_gate1b.
import json, os, time, gc
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

X_SEEDS, X_REF = [42, 1, 2, 3, 4], 42
def xpath(name): return os.path.join(OUT_DIR, f"alt1x{SFX}_{name}")
def safe_read(fn, path, tries=4):
    # Drive can drop mid-read in long sessions (Errno 107): remount and retry instead of stopping
    for k in range(tries):
        try:
            return fn(path)
        except (OSError, ValueError) as e:
            print(f"  read failed ({type(e).__name__}), remounting Drive, attempt {k + 1}/{tries}")
            gc.collect(); time.sleep(5)
            try:
                from google.colab import drive
                drive.mount('/content/drive', force_remount=True)
            except Exception as e2:
                print("  remount error:", e2)
    raise RuntimeError(f"could not read {path}")
def read_json(path):
    with open(path) as f: return json.load(f)
def a1top(ds, bb, s): return safe_read(np.load, os.path.join(OUT_DIR, f"alt1{SFX}_top10_{ds}_{bb}_seed{s}.npy"))
def jaccard(a, b):
    inter = (a[:, :, None] == b[:, None, :]).sum((1, 2))
    return inter / (2 * a.shape[1] - inter)
def spearman(x, y): return np.corrcoef(rankdata(x), rankdata(y))[0, 1]

def mostpop_ndcg(D):
    # MostPop with history items removed; ties broken at random (expected NDCG@10), as expected_ndcg in Gate 1b
    pop = D["pop"][1:].astype(np.int64); srt = np.sort(pop); out_ = []
    for u in D["users"]:
        h = set(D["train_seq"][u]) | {D["valid_item"][u]}; t = D["test_item"][u]
        if t in h: out_.append(0.0); continue
        pt = pop[t - 1]; hp = np.array([pop[i - 1] for i in h])
        g = len(srt) - np.searchsorted(srt, pt, side="right") - int((hp > pt).sum())
        e = int(np.searchsorted(srt, pt, side="right") - np.searchsorted(srt, pt, side="left")) - 1 - int((hp == pt).sum())
        if g >= 10: out_.append(0.0); continue
        out_.append(float((_CUM[min(g + 1 + e, 1000)] - _CUM[g]) / (e + 1)))   # ranks beyond 10 add nothing, so clipping is exact
    return np.array(out_)

cal, hit, items, groups = [], [], [], []
for ds in DATASETS:
    D = load_dataset(ds)
    pop = D["pop"].astype(float); pop_pct = np.zeros_like(pop); pop_pct[1:] = rankdata(pop[1:]) / (len(pop) - 1)
    tail = np.zeros(len(pop), bool); tail[1:] = pop_pct[1:] <= 0.80              # long tail: bottom 80% of items by popularity
    mp = mostpop_ndcg(D)
    n = len(D["users"]); half_B = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5
    for bb in BACKBONES:
        cfs = {s: safe_read(pd.read_pickle, t1path(ds, bb, s)).reset_index(drop=True) for s in X_SEEDS}
        det = {s: a1top(ds, bb, s) for s in X_SEEDS}
        # ---------- Gap 1: calibration (all test users, as Gate 1) ----------
        for s in X_SEEDS:
            r = cfs[s].rank_cf.values.astype(float)
            meta = safe_read(read_json, t1path(ds, bb, s).replace(".pkl", "_meta.json"))
            cal.append({"dataset": ds, "backbone": bb, "seed": s, "users": n, "items": D["n_items"],
                        "test_ndcg10": float(ndcg_from_rank(r).mean()), "test_hr10": float((r <= 10).mean()),
                        "mostpop_ndcg10": float(mp.mean()), "ratio_to_mostpop": float(ndcg_from_rank(r).mean() / max(mp.mean(), 1e-12)),
                        "epochs": meta.get("epochs"), "best_valid_ndcg10": meta.get("best_valid_ndcg10")})
        # ---------- Gap 2a: does the hit itself depend on the seed? (half B) ----------
        tgt = cfs[X_REF].target.values[half_B]
        hits = np.stack([(det[s][half_B] == tgt[:, None]).any(1) for s in X_SEEDS], 1); k = hits.sum(1)
        u = cfs[X_REF].u_topk_instability.values[half_B]; anyhit = k >= 1; flip = (k > 0) & (k < len(X_SEEDS))
        hit.append({"dataset": ds, "backbone": bb, "n_half_B": int(half_B.sum()),
                    "hr10_mean_over_seeds": float(hits.mean()), "p_hit_any_seed": float(anyhit.mean()),
                    "p_hit_all_seeds": float((k == len(X_SEEDS)).mean()),
                    "p_all_given_any": float((k == len(X_SEEDS)).sum() / max(anyhit.sum(), 1)),
                    "p_flip": float(flip.mean()), "p_flip_given_any": float(flip.sum() / max(anyhit.sum(), 1)),
                    "union_hr10_over_mean_hr10": float(anyhit.mean() / max(hits.mean(), 1e-12)),
                    "auroc_u_flip_given_any": float(roc_auc_score(flip[anyhit], u[anyhit])) if 0 < flip[anyhit].sum() < anyhit.sum() else np.nan})
        # ---------- Gap 2b: which items are arbitrary? (half B) ----------
        L = np.stack([det[s][half_B] for s in X_SEEDS], 1)                            # users x seeds x 10
        flat = L.reshape(len(L), -1)
        cnt = np.zeros_like(flat)
        for j in range(flat.shape[1]): cnt[:, j] = (flat == flat[:, [j]]).sum(1)      # in how many seeds the item appears
        first = np.ones_like(flat, bool)                                               # count each distinct item once per user
        for j in range(1, flat.shape[1]): first[:, j] = ~(flat[:, :j] == flat[:, [j]]).any(1)
        ids, c = flat[first], cnt[first]
        cons, arb = ids[c == len(X_SEEDS)], ids[c == 1]
        ref_items = np.unique(L[:, 0]); all_items = np.unique(flat)
        items.append({"dataset": ds, "backbone": bb,
                      "share_consensus_slots": float((c == len(X_SEEDS)).sum() * len(X_SEEDS) / flat.size),
                      "share_arbitrary_slots": float((c == 1).sum() / flat.size),
                      "pop_pct_consensus_median": float(np.median(pop_pct[cons])) if len(cons) else np.nan,
                      "pop_pct_arbitrary_median": float(np.median(pop_pct[arb])) if len(arb) else np.nan,
                      "longtail_share_consensus": float(tail[cons].mean()) if len(cons) else np.nan,
                      "longtail_share_arbitrary": float(tail[arb].mean()) if len(arb) else np.nan,
                      "coverage_ref_seed": int(len(ref_items)), "coverage_union_5_seeds": int(len(all_items)),
                      "coverage_ratio": float(len(all_items) / len(ref_items))})
        # ---------- Gap 2c: who is affected? Dis@10 by user group (outcome as Gate 1: ref 42, seeds 1 to 4) ----------
        oth = [s for s in X_SEEDS if s != X_REF]
        dis = 1 - np.mean([jaccard(det[i][half_B], det[j][half_B]) for a, i in enumerate(oth) for j in oth[a + 1:]], 0)
        c42 = cfs[X_REF].loc[half_B].reset_index(drop=True)
        r42 = c42.rank_cf.values.astype(float)
        G = {"hist_len_quintile": pd.qcut(rankdata(c42.hist_len.values, "ordinal"), 5, labels=[1, 2, 3, 4, 5]),
             "target_pop_quintile": pd.qcut(rankdata(c42.target_pop.values, "ordinal"), 5, labels=[1, 2, 3, 4, 5]),
             "accuracy_group": pd.Series(np.select([r42 <= 10, r42 <= 100], ["hit@10", "rank 11-100"], "rank >100"))}
        for gname, gv in G.items():
            for lev, v in pd.Series(dis).groupby(np.asarray(gv)).agg(["mean", "size"]).iterrows():
                groups.append({"dataset": ds, "backbone": bb, "grouping": gname, "level": str(lev),
                               "mean_dis10": float(v["mean"]), "n": int(v["size"])})
        print(f"{ds:26s} {bb:7s} | NDCG@10 {np.mean([x['test_ndcg10'] for x in cal[-5:]]):.4f} (MostPop {mp.mean():.4f}) | "
              f"HR@10 {hits.mean():.3f} any {anyhit.mean():.3f} flip|any {flip.sum() / max(anyhit.sum(), 1):.2f} | "
              f"long tail cons {items[-1]['longtail_share_consensus']:.2f} arb {items[-1]['longtail_share_arbitrary']:.2f}")
        del cfs, det, L, flat, cnt, first, dis, c42; gc.collect()
    del D; gc.collect()

cal, hit, items, groups = map(pd.DataFrame, (cal, hit, items, groups))
cal.to_csv(xpath("calibration.tsv"), sep="\t", index=False); hit.to_csv(xpath("hit_flip.tsv"), sep="\t", index=False)
items.to_csv(xpath("items.tsv"), sep="\t", index=False); groups.to_csv(xpath("groups.tsv"), sep="\t", index=False)

# ---------- pair-level link between model quality and arbitrariness (n = 15, descriptive) ----------
pq = cal.groupby(["dataset", "backbone"]).test_ndcg10.mean().rename("ndcg")
pdis = groups[groups.grouping == "accuracy_group"].assign(w=lambda d: d.mean_dis10 * d.n) \
    .groupby(["dataset", "backbone"]).apply(lambda d: d.w.sum() / d.n.sum()).rename("dis")
pair = pd.concat([pq, pdis], axis=1).reset_index()
pair.to_csv(xpath("pair_quality_vs_dis.tsv"), sep="\t", index=False)
print("\nSpearman(pair NDCG@10, pair mean Dis@10), n = 15:", round(spearman(pair.ndcg, pair.dis), 3))
print(cal.groupby(["dataset", "backbone"])[["test_ndcg10", "mostpop_ndcg10", "ratio_to_mostpop"]].mean().round(4).to_string())
print(hit.round(3).to_string())

# ---------- figures ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
colors = dict(zip(DATASETS, ["#2f5d8a", "#c07a2c", "#5a8f4e", "#8a3b6f", "#6b6a66"]))
order = {"hist_len_quintile": ["1", "2", "3", "4", "5"], "target_pop_quintile": ["1", "2", "3", "4", "5"],
         "accuracy_group": ["hit@10", "rank 11-100", "rank >100"]}
for ax, gname in zip(axes, order):
    sub = groups[groups.grouping == gname]
    for (ds, bb), d in sub.groupby(["dataset", "backbone"]):
        d = d.set_index("level").reindex(order[gname])
        ax.plot(range(len(d)), d.mean_dis10.values, marker="o", color=colors[ds], lw=1, ms=3, alpha=0.8,
                ls={"SASRec": "-", "GRU4Rec": "--", "DAE": ":"}[bb], label=f"{ds}/{bb}")
    ax.set_xticks(range(len(order[gname]))); ax.set_xticklabels(order[gname], fontsize=8)
    ax.set_title(gname.replace("_", " "), fontsize=9); ax.set_ylabel("mean Dis@10 (half B)", fontsize=8)
axes[2].legend(fontsize=6, frameon=False, ncol=1, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout(); plt.savefig(xpath("fig_groups.png"), dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(13, 4)); xx = np.arange(len(items)); w = 0.38
ax.bar(xx - w / 2, items.longtail_share_consensus, w, label="items in all 5 seeds' lists", color="#2f5d8a")
ax.bar(xx + w / 2, items.longtail_share_arbitrary, w, label="items in exactly 1 seed's list", color="#c07a2c")
ax.set_xticks(xx); ax.set_xticklabels([f"{d[:12]}/{b}" for d, b in zip(items.dataset, items.backbone)], rotation=45, ha="right", fontsize=7)
ax.set_ylabel("share of long-tail items (bottom 80%)"); ax.legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(xpath("fig_items.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
