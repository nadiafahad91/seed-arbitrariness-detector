# ==== Gate 4 (pre-registered 22 Nov 2026): targeted ensembling of flagged users ====
# Run in the Gate 3 notebook (pcr_rec_gate3.ipynb) on a T4, after its first 7 code cells only
# (configuration, Drive, setup, data, models, ranking pass, training). Do not run its W1/W2 or W6 cells.
# Part 1 (GPU) builds the ensemble lists and saves each to Drive at once (resumable). Part 2 (CPU) applies the criteria.
from scipy.stats import rankdata

G4_BB      = ["SASRec", "GRU4Rec", "DAE", "BERT4Rec"]
G4_DEPLOY  = {"X": [42, 1, 2], "Y": [3, 4, 5], "Z": [6, 7, 8]}   # base model = first seed
G4_BUDGETS = [0.10, 0.20, 0.30, 0.50]
G4_PRIMARY = 0.20
G4_RAND, G4_BOOT = 1000, 1000
OLD_BB, OLD_SEEDS = ["SASRec", "GRU4Rec", "DAE"], [42, 1, 2, 3, 4]
def g4(name): return os.path.join(OUT_DIR, f"gate4{SFX}_{name}")
def old(name): return os.path.join(OUT_DIR, f"gate1b{SFX}_{name}")
def alt(prefix, name): return os.path.join(OUT_DIR, f"{prefix}{SFX}_{name}")
def is_old(bb, s): return bb in OLD_BB and s in OLD_SEEDS
def model_path(ds, bb, s): return old(f"model_{ds}_{bb}_seed{s}.pt") if is_old(bb, s) else g3(f"model_{ds}_{bb}_seed{s}.pt")
def tier1_path(ds, bb, s): return old(f"tier1_{ds}_{bb}_seed{s}.pkl") if is_old(bb, s) else g3(f"tier1_{ds}_{bb}_seed{s}.pkl")
def top50_path(ds, bb, s): return alt("alt1g2", f"top50_{ds}_{bb}_seed{s}.npz") if is_old(bb, s) else g3(f"top50_{ds}_{bb}_seed{s}.npz")
def load_m(ds, bb, s, D):
    m = MODELS[bb](D["n_items"], D["max_len"]).to(DEVICE)
    m.load_state_dict(safe_call(torch.load, model_path(ds, bb, s), map_location=DEVICE)); m.eval(); return m
def read_top10(path):
    def rd(p):
        with np.load(p) as z: return z["ids"][:, :10].astype(np.int32).copy()
    return safe_call(rd, path)

# ---------------- Part 1: ensemble top-10 lists (GPU) ----------------
def ensemble_top10(models, D, batch=256):
    N, L, out_ = D["n_items"], D["max_len"], []
    with torch.no_grad():
        for b in range(0, len(D["users"]), batch):
            hists = [D["train_seq"][u] + [D["valid_item"][u]] for u in D["users"][b:b + batch]]
            x = left_pad(hists, L).to(DEVICE); hmask = history_mask(hists, N)
            p = sum(m.scores(m(x)[:, -1]).masked_fill(hmask, -1e9).softmax(1) for m in models)
            out_.append((p.topk(10, dim=1).indices + 1).int().cpu().numpy())
    return np.concatenate(out_)

set_determinism(False)
t0 = time.time()
for ds in DATASETS:
    need = [(bb, k) for bb in G4_BB for k in G4_DEPLOY if not exists(g4(f"ens_{ds}_{bb}_{k}.npy"))]
    if not need:
        print(f"{ds}: ensembles already on Drive"); continue
    D = load_dataset(ds)
    for bb, k in need:
        ms = [load_m(ds, bb, s, D) for s in G4_DEPLOY[k]]
        safe_call(np.save, g4(f"ens_{ds}_{bb}_{k}.npy"), ensemble_top10(ms, D))
        del ms
        if DEVICE == "cuda": torch.cuda.empty_cache()
        print(f"  {ds} / {bb} / {k} {G4_DEPLOY[k]}: saved ({(time.time() - t0) / 60:.1f} min)")
    del D; gc.collect()

# ---------------- Part 2: criteria (CPU) ----------------
def jac(a, b, chunk=20000):
    out_ = np.empty(len(a))
    for i in range(0, len(a), chunk):
        x, y = a[i:i + chunk], b[i:i + chunk]
        inter = (x[:, :, None] == y[:, None, :]).sum((1, 2)); out_[i:i + chunk] = inter / (20 - inter)
    return out_
def ndcg(lists, target):
    hit = lists == target[:, None]; pos = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    return np.where(pos > 0, 1 / np.log2(np.maximum(pos, 1) + 1.0), 0.0)
def ci(v): return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

KEYS = list(G4_DEPLOY); PAIRS = [(a, b) for n, a in enumerate(KEYS) for b in KEYS[n + 1:]]
rows, curves = [], []
for ds in DATASETS:
    for bb in G4_BB:
        base = {k: G4_DEPLOY[k][0] for k in KEYS}
        cf = {k: safe_call(pd.read_pickle, tier1_path(ds, bb, base[k])).reset_index(drop=True) for k in KEYS}
        n = len(cf["X"]); hB = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5; nb = int(hB.sum())
        single = {k: read_top10(top50_path(ds, bb, base[k]))[hB] for k in KEYS}
        ens = {k: safe_call(np.load, g4(f"ens_{ds}_{bb}_{k}.npy"))[hB] for k in KEYS}
        tgt = cf["X"].target.values[hB]
        J = {(a, b): {(i, j): jac((ens if i else single)[a], (ens if j else single)[b]) for i in (0, 1) for j in (0, 1)} for a, b in PAIRS}
        def dis_of(flags):
            tot = np.zeros(nb)
            for a, b in PAIRS:
                fa, fb, Jp = flags[a], flags[b], J[(a, b)]
                tot += np.where(fa & fb, Jp[(1, 1)], np.where(fa, Jp[(1, 0)], np.where(fb, Jp[(0, 1)], Jp[(0, 0)])))
            return 1 - tot / len(PAIRS)
        def nd_of(flags): return float(np.mean([ndcg(np.where(flags[k][:, None], ens[k], single[k]), tgt).mean() for k in KEYS]))
        none = {k: np.zeros(nb, bool) for k in KEYS}; allf = {k: np.ones(nb, bool) for k in KEYS}
        d0, d100 = dis_of(none), dis_of(allf); R100 = d0.mean() - d100.mean()
        rng = np.random.default_rng(SPLIT_SEED); diff = d0 - d100
        b0 = [diff[rng.integers(0, nb, nb)].mean() for _ in range(G4_BOOT)]
        nd0, nd100 = nd_of(none), nd_of(allf)
        row = {"dataset": ds, "backbone": bb, "n_half_B": nb, "dis_single": float(d0.mean()), "dis_full_ensemble": float(d100.mean()),
               "R100": float(R100), "R100_lo": ci(b0)[0], "R100_hi": ci(b0)[1], "G4_0": bool(R100 > 0 and ci(b0)[0] > 0),
               "ndcg_single": nd0, "ndcg_full_ensemble": nd100}
        for det in ["u_topk_instability", "d_entropy"]:
            for b in G4_BUDGETS:
                k_ = int(round(b * nb))
                tf = {}
                for k in KEYS:
                    f = np.zeros(nb, bool); f[np.argsort(-cf[k][det].values[hB], kind="stable")[:k_]] = True; tf[k] = f
                Rt = d0.mean() - dis_of(tf).mean()
                rng = np.random.default_rng(SPLIT_SEED); Rr = []
                for _ in range(G4_RAND):
                    fl = {}
                    for k in KEYS:
                        f = np.zeros(nb, bool); f[rng.choice(nb, k_, replace=False)] = True; fl[k] = f
                    Rr.append(d0.mean() - dis_of(fl).mean())
                Rr = np.array(Rr); med, p975 = float(np.median(Rr)), float(np.percentile(Rr, 97.5))
                ndt = nd_of(tf)
                curves.append({"dataset": ds, "backbone": bb, "detector": det, "budget": b, "R_targeted": float(Rt),
                               "R_random_median": med, "R_random_p975": p975, "ratio_to_random": float(Rt / med) if med > 0 else np.nan,
                               "share_of_R100": float(Rt / R100) if R100 > 0 else np.nan, "ndcg_rel_change": ndt / nd0 - 1,
                               "serving_passes": 1 + b * (len(G4_DEPLOY["X"]) - 1) + (20 if det == "u_topk_instability" else 0)})
                if b == G4_PRIMARY:
                    tag = "" if det == "u_topk_instability" else "_dent"
                    row.update({f"R_targeted{tag}": float(Rt), f"R_random_median{tag}": med, f"R_random_p975{tag}": p975,
                                f"ratio_to_random{tag}": float(Rt / med) if med > 0 else np.nan,
                                f"share_of_R100{tag}": float(Rt / R100) if R100 > 0 else np.nan, f"ndcg_rel_change{tag}": ndt / nd0 - 1,
                                f"G4_1{tag}": bool(med > 0 and Rt >= 1.5 * med and Rt > p975),
                                f"G4_2{tag}": bool(R100 > 0 and Rt / R100 >= 0.40), f"G4_3{tag}": bool(ndt / nd0 - 1 >= -0.01)})
        rows.append(row)
        print(f"{ds:26s} {bb:8s} | Dis single {d0.mean():.3f} full ens {d100.mean():.3f} | R100 {R100:+.4f} | "
              f"targeted20 {row['R_targeted']:+.4f} (x{row['ratio_to_random']:.2f} random, {row['share_of_R100']:.0%} of full) | "
              f"NDCG {row['ndcg_rel_change']:+.2%} | d_entropy {row['share_of_R100_dent']:.0%} of full")
        del J, single, ens, cf; gc.collect()

P4 = pd.DataFrame(rows); C4 = pd.DataFrame(curves)
safe_call(P4.to_csv, g4("pairs.tsv"), sep="\t", index=False); safe_call(C4.to_csv, g4("budgets.tsv"), sep="\t", index=False)
cnt = {c: int(P4[c].sum()) for c in ["G4_0", "G4_1", "G4_2", "G4_3"]}
cnt_d = {c: int(P4[f"{c}_dent"].sum()) for c in ["G4_1", "G4_2", "G4_3"]}
G0 = cnt["G4_0"] >= 16
G1, G2, G3 = (G0 and cnt["G4_1"] >= 14), (G0 and cnt["G4_2"] >= 14), (G0 and cnt["G4_3"] >= 14)
if not G0:            decision = "G4-0 failed: ensembling does not stabilise; G4-1 to G4-3 not evaluated"
elif G1 and G2 and G3: decision = "PASS: tool claim (>= 40% of the stabilisation at 20% of the extra serving cost, no accuracy loss)"
elif G1 and not G2:   decision = "PARTIAL: the detector finds where ensembling helps most, but most benefit needs broad ensembling"
elif not G1:          decision = "NEGATIVE: targeting does not beat random; the paper stays analytical"
else:                 decision = "G4-1 and G4-2 pass but G4-3 fails: accuracy cost reported; no tool claim"
thr = {"G4_0": 16, "G4_1": 14, "G4_2": 14, "G4_3": 14}
border = {c: v for c, v in cnt.items() if abs(v - thr[c]) <= 1}
verdict = {"counts_of_20": cnt, "G4_0": G0, "G4_1": G1, "G4_2": G2, "G4_3": G3, "decision": decision, "borderline": border,
           "secondary_d_entropy_counts_of_20": cnt_d,
           "median_share_of_R100_at_20pct": float(P4.share_of_R100.median()),
           "median_share_of_R100_at_20pct_d_entropy": float(P4.share_of_R100_dent.median())}
safe_call(save_json, verdict, g4("verdict.json"))
print(json.dumps(verdict, indent=2))

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for ax, bb in zip(axes, G4_BB):
    for det, col in [("u_topk_instability", "#2f5d8a"), ("d_entropy", "#c07a2c")]:
        d = C4[(C4.backbone == bb) & (C4.detector == det)]
        for ds, g in d.groupby("dataset"):
            ax.plot(g.budget, g.share_of_R100, marker="o", ms=3, lw=1, color=col, alpha=0.7)
    ax.plot([0, 1], [0, 1], ls=":", color="#52514e", lw=1)
    ax.set_title(bb, fontsize=9); ax.set_xlabel("share of users given the ensemble", fontsize=8); ax.set_xlim(0, 0.55)
axes[0].set_ylabel("share of full-ensemble stabilisation"); axes[0].plot([], [], color="#2f5d8a", label="MC detector")
axes[0].plot([], [], color="#c07a2c", label="d_entropy"); axes[0].plot([], [], ls=":", color="#52514e", label="random (expected)")
axes[0].legend(fontsize=7, frameon=False); plt.tight_layout(); safe_call(plt.savefig, g4("fig_budgets.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
