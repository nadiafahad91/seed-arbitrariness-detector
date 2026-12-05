# ==== Alternative 1, Gate 2 (pre-registered 19 Nov 2026): Test A (MC vs score geometry), Test B (targeted stabilization) ====
# Run after the Gate 1b notebook cells 1 to 7 (configuration, Drive, setup, data, models, Stage-2 helpers, training cell)
# and after the alternative-1 Gate 1 cell (its alt1_top10_*.npy files must be on Drive). T4 for inference only.
# Everything is read from and written to the Drive folder pcr_rec_gate1b. Nothing goes to /content.
import json, os, time
import numpy as np, pandas as pd, torch
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

G2_SEEDS  = [42, 1, 2, 3, 4]
G2_REF    = 42
G2_PRED   = "u_topk_instability"
G2_GEOM   = ["g_gap10_raw", "g_gap10_norm", "g_top20_flat", "d_entropy"]
G2_BUDGET = 0.20
G2_BOOT   = 1000
G2_RAND   = 1000
G2_ENS    = [(42, 1), (2, 3)]          # disjoint 2-seed ensembles (descriptive upper bound)
def g2path(name): return os.path.join(OUT_DIR, f"alt1g2{SFX}_{name}")
def a1top(ds, bb, s): return np.load(os.path.join(OUT_DIR, f"alt1{SFX}_top10_{ds}_{bb}_seed{s}.npy"))

# ---------- 1. inference (resumable) ----------
def batches(D, batch=256):
    N, L = D["n_items"], D["max_len"]
    for b in range(0, len(D["users"]), batch):
        hists = [D["train_seq"][u] + [D["valid_item"][u]] for u in D["users"][b:b + batch]]
        yield left_pad(hists, L).to(DEVICE), history_mask(hists, N)

def infer_seed(model, D, seed):
    # deterministic top-50 (ids, logits) and the MC-dropout mean top-10, replaying the Gate 1b MC passes
    ids, logit, mc, inst = [], [], [], []
    torch.manual_seed(seed)                                   # as before rank_users in the training cell
    with torch.no_grad():
        for x, hmask in batches(D):
            model.eval()
            s = model.scores(model(x)[:, -1]).masked_fill(hmask, -1e9)
            tv, ti = s.topk(50, dim=1)
            ids.append((ti + 1).int().cpu().numpy()); logit.append(tv.float().cpu().numpy())
            topset = torch.zeros_like(s, dtype=torch.bool); topset.scatter_(1, s.topk(20, dim=1).indices, True)
            model.train(); psum = torch.zeros_like(s); jac = torch.zeros(len(s), device=DEVICE)
            for _ in range(MC_PASSES):
                st = model.scores(model(x)[:, -1]).masked_fill(hmask, -1e9)
                psum += st.softmax(1)
                inter = topset.gather(1, st.topk(20, dim=1).indices).sum(1).float(); jac += inter / (40 - inter)
            model.eval()
            mc.append((psum.topk(10, dim=1).indices + 1).int().cpu().numpy())
            inst.append((1 - jac / MC_PASSES).cpu().numpy())
    return np.concatenate(ids), np.concatenate(logit), np.concatenate(mc), np.concatenate(inst)

def infer_ensemble(models, D):
    out_ = []
    with torch.no_grad():
        for x, hmask in batches(D):
            p = sum(m.scores(m(x)[:, -1]).masked_fill(hmask, -1e9).softmax(1) for m in models)
            out_.append((p.topk(10, dim=1).indices + 1).int().cpu().numpy())
    return np.concatenate(out_)

t0 = time.time(); replay = []
for ds in DATASETS:
    need = [(bb, s) for bb in BACKBONES for s in G2_SEEDS if not os.path.exists(g2path(f"mctop10_{ds}_{bb}_seed{s}.npy"))]
    need_e = [(bb, e) for bb in BACKBONES for e in G2_ENS if not os.path.exists(g2path(f"enstop10_{ds}_{bb}_{e[0]}_{e[1]}.npy"))]
    if not need and not need_e:
        print(f"{ds}: Gate 2 inference already on Drive"); continue
    D = load_dataset(ds)
    for bb, s in need:
        m = load_model(ds, bb, s, D)
        ids, logit, mc, inst = infer_seed(m, D, s)
        np.savez(g2path(f"top50_{ds}_{bb}_seed{s}.npz"), ids=ids, logit=logit.astype(np.float32), inst=inst)
        np.save(g2path(f"mctop10_{ds}_{bb}_seed{s}.npy"), mc)
        del m; print(f"  {ds} / {bb} / seed {s}: saved ({(time.time() - t0) / 60:.1f} min)")
    for bb, e in need_e:
        ms = [load_model(ds, bb, s, D) for s in e]
        np.save(g2path(f"enstop10_{ds}_{bb}_{e[0]}_{e[1]}.npy"), infer_ensemble(ms, D))
        del ms; print(f"  {ds} / {bb} / ensemble {e}: saved ({(time.time() - t0) / 60:.1f} min)")
    del D
    if DEVICE == "cuda": torch.cuda.empty_cache()

# ---------- helpers ----------
def jaccard(a, b):
    inter = (a[:, :, None] == b[:, None, :]).sum((1, 2))
    return inter / (2 * a.shape[1] - inter)
def spearman(x, y): return np.corrcoef(rankdata(x), rankdata(y))[0, 1]
def resid(v, R): return v - R @ np.linalg.lstsq(R, v, rcond=None)[0]
def partial_spearman(x, y, Z):
    R = np.column_stack([np.ones(len(x))] + [rankdata(z) for z in Z.T])
    return np.corrcoef(resid(rankdata(x), R), resid(rankdata(y), R))[0, 1]
def ci(v): return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
def ndcg_list(lists, target):
    hit = lists == target[:, None]
    pos = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    return np.where(pos > 0, 1 / np.log2(np.maximum(pos, 1) + 1.0), 0.0)
def auroc_top(x, y):
    lab = (y >= np.quantile(y, 0.8)).astype(int)
    return roc_auc_score(lab, x) if 0 < lab.sum() < len(lab) else np.nan

# ---------- 2. Test A and Test B per pair ----------
rowsA, rowsB, figB = [], [], {}
for ds in DATASETS:
    for bb in BACKBONES:
        cfs = {s: pd.read_pickle(t1path(ds, bb, s)).reset_index(drop=True) for s in G2_SEEDS}
        npz = {s: np.load(g2path(f"top50_{ds}_{bb}_seed{s}.npz")) for s in G2_SEEDS}
        det = {s: npz[s]["ids"][:, :10] for s in G2_SEEDS}
        mc  = {s: np.load(g2path(f"mctop10_{ds}_{bb}_seed{s}.npy")) for s in G2_SEEDS}
        n = len(det[G2_REF]); half_B = np.random.default_rng(SPLIT_SEED).random(n) >= 0.5; half_A = ~half_B
        for s in G2_SEEDS:                     # replay checks (logged, not gating)
            replay.append({"dataset": ds, "backbone": bb, "seed": s,
                           "det_top10_match_alt1": float((det[s] == a1top(ds, bb, s)).all(1).mean()),
                           "max_abs_diff_u_topk_instability": float(np.abs(npz[s]["inst"] - cfs[s][G2_PRED].values).max()),
                           "spearman_replay_vs_tier1": spearman(npz[s]["inst"], cfs[s][G2_PRED].values)})
        # ----- Test A (reference 42, outcome from seeds 1 to 4, as in Gate 1) -----
        others = [s for s in G2_SEEDS if s != G2_REF]
        pairs_o = [(i, j) for k, i in enumerate(others) for j in others[k + 1:]]
        dis = 1 - np.mean([jaccard(det[i], det[j]) for i, j in pairs_o], axis=0)
        L = npz[G2_REF]["logit"].astype(np.float64); c = cfs[G2_REF]
        span = np.maximum(L[:, 0] - L[:, 49], 1e-12)
        geom = {"g_gap10_raw": -(L[:, 9] - L[:, 10]), "g_gap10_norm": -(L[:, 9] - L[:, 10]) / span,
                "g_top20_flat": -(L[:, 0] - L[:, 19]) / span, "d_entropy": c["d_entropy"].values.astype(float)}
        rhoA = {g: spearman(geom[g][half_A], dis[half_A]) for g in G2_GEOM}
        gstar = max(rhoA, key=rhoA.get)
        rank = c.rank_cf.values.astype(float); rank[~np.isfinite(rank)] = rank[np.isfinite(rank)].max() + 1
        x = c[G2_PRED].values.astype(float)[half_B]; y = dis[half_B]; g = geom[gstar][half_B]
        Z = np.column_stack([g, np.log(c.hist_len.values.astype(float))[half_B], np.log(rank)[half_B]])
        m = len(y); rng = np.random.default_rng(SPLIT_SEED); bp, bg, bd = [], [], []
        for _ in range(G2_BOOT):
            i = rng.integers(0, m, m)
            r_mc, r_g = spearman(x[i], y[i]), spearman(g[i], y[i])
            bp.append(partial_spearman(x[i], y[i], Z[i])); bg.append(r_g); bd.append(r_mc - r_g)
        pr, rg, rmc = partial_spearman(x, y, Z), spearman(g, y), spearman(x, y)
        rowA = {"dataset": ds, "backbone": bb, "G_star": gstar, **{f"rhoA_{k}": v for k, v in rhoA.items()},
                "rho_mc_B": rmc, "rho_G_B": rg, "A2_lo": ci(bg)[0], "A2_hi": ci(bg)[1],
                "A2_pass": bool(rg >= 0.30 and ci(bg)[0] > 0),
                "A1_partial": pr, "A1_lo": ci(bp)[0], "A1_hi": ci(bp)[1], "A1_pass": bool(pr >= 0.15 and ci(bp)[0] > 0),
                "A3_diff": rmc - rg, "A3_lo": ci(bd)[0], "A3_hi": ci(bd)[1],
                "A3_auroc_mc": auroc_top(x, y), "A3_auroc_G": auroc_top(g, y)}
        rowsA.append(rowA)
        # ----- Test B (all 10 seed pairs, half B) -----
        S = G2_SEEDS; P = [(i, j) for k, i in enumerate(S) for j in S[k + 1:]]
        dB = {s: det[s][half_B] for s in S}; mB = {s: mc[s][half_B] for s in S}; nb = int(half_B.sum())
        J = {(i, j): {(a, b): jaccard((mB if a else dB)[i], (mB if b else dB)[j]) for a in (0, 1) for b in (0, 1)} for i, j in P}
        def dis_policy(flags):                 # flags: seed -> bool array (True = MC-mean list)
            tot = np.zeros(nb)
            for i, j in P:
                fi, fj = flags[i], flags[j]; Jp = J[(i, j)]
                tot += np.where(fi & fj, Jp[(1, 1)], np.where(fi, Jp[(1, 0)], np.where(fj, Jp[(0, 1)], Jp[(0, 0)])))
            return 1 - tot / len(P)
        k = int(round(G2_BUDGET * nb))
        def top_flags(s):
            f = np.zeros(nb, bool); f[np.argsort(-cfs[s][G2_PRED].values[half_B], kind="stable")[:k]] = True; return f
        none = {s: np.zeros(nb, bool) for s in S}; allf = {s: np.ones(nb, bool) for s in S}
        tgt = {s: top_flags(s) for s in S}
        d0, d100, dt = dis_policy(none), dis_policy(allf), dis_policy(tgt)
        R100, Rt = d0.mean() - d100.mean(), d0.mean() - dt.mean()
        rng = np.random.default_rng(SPLIT_SEED); Rr = []
        for _ in range(G2_RAND):
            fl = {}
            for s in S:
                f = np.zeros(nb, bool); f[rng.choice(nb, k, replace=False)] = True; fl[s] = f
            Rr.append(d0.mean() - dis_policy(fl).mean())
        Rr = np.array(Rr); medR = float(np.median(Rr))
        diff = d0 - d100; rng = np.random.default_rng(SPLIT_SEED)
        b0 = [diff[rng.integers(0, nb, nb)].mean() for _ in range(G2_BOOT)]
        tB = cfs[G2_REF].target.values[half_B]
        nd0 = np.mean([ndcg_list(dB[s], tB).mean() for s in S])
        ndt = np.mean([ndcg_list(np.where(tgt[s][:, None], mB[s], dB[s]), tB).mean() for s in S])
        nd100 = np.mean([ndcg_list(mB[s], tB).mean() for s in S])
        ens = [np.load(g2path(f"enstop10_{ds}_{bb}_{e[0]}_{e[1]}.npy"))[half_B] for e in G2_ENS]
        B0 = bool(R100 > 0 and ci(b0)[0] > 0)
        rowsB.append({"dataset": ds, "backbone": bb, "dis_none": d0.mean(), "dis_all_mc": d100.mean(), "dis_targeted": dt.mean(),
                      "R100": R100, "R100_lo": ci(b0)[0], "R100_hi": ci(b0)[1], "B0_pass": B0,
                      "R_targeted": Rt, "R_random_median": medR, "R_random_p975": float(np.percentile(Rr, 97.5)),
                      "B1_ratio": Rt / medR if medR > 0 else np.nan,
                      "B1_pass": bool(medR > 0 and Rt / medR >= 1.5 and Rt > np.percentile(Rr, 97.5)),
                      "ndcg_none": nd0, "ndcg_targeted": ndt, "ndcg_all_mc": nd100, "B2_rel_change": ndt / nd0 - 1,
                      "B2_pass": bool(ndt / nd0 - 1 >= -0.01),
                      "B3_share_of_R100": Rt / R100 if R100 != 0 else np.nan,
                      "dis_single_42_vs_2": float(1 - jaccard(dB[42], dB[2]).mean()),
                      "dis_ensemble_42+1_vs_2+3": float(1 - jaccard(ens[0], ens[1]).mean())})
        figB[(ds, bb)] = (Rr, Rt, R100)
        print(f"{ds:26s} {bb:7s} | A: G*={gstar:13s} rho_mc {rmc:.3f} rho_G {rg:.3f} partial {pr:+.3f} "
              f"[{ci(bp)[0]:+.3f}] | B: R100 {R100:+.4f} Rt {Rt:+.4f} Rrand {medR:+.4f} ndcg {ndt / nd0 - 1:+.3%}")

A = pd.DataFrame(rowsA); Bt = pd.DataFrame(rowsB)
A.to_csv(g2path("testA.tsv"), sep="\t", index=False); Bt.to_csv(g2path("testB.tsv"), sep="\t", index=False)
pd.DataFrame(replay).to_csv(g2path("mc_replay_check.tsv"), sep="\t", index=False)

# ---------- 3. criteria and decision ----------
cA1, cA2 = int(A.A1_pass.sum()), int(A.A2_pass.sum())
cB0 = int(Bt.B0_pass.sum()); cB1 = int(Bt.B1_pass.sum()); cB2 = int(Bt.B2_pass.sum())
A1, A2 = cA1 >= 10, cA2 >= 10
B0 = cB0 >= 10; B1 = B0 and cB1 >= 10; B2 = B0 and cB2 >= 10
framing = ("uncertainty adds beyond score geometry" if A1 else
           "zero-cost single-pass geometry detector" if A2 else "AUDIT: both failed, check for a bug")
testA = A1 or A2; testB = B0 and B1 and B2
decision = ("GO: full paper (detection and action)" if testA and testB else
            "GO: analytical paper; Test B reported as negative" if testA else "STOP and audit")
border = {k: v for k, v in {"A1": cA1, "A2": cA2, "B0": cB0, "B1": cB1, "B2": cB2}.items() if v in (9, 10)}
rp = pd.DataFrame(replay)
verdict = {"A1_pairs": cA1, "A1": A1, "A2_pairs": cA2, "A2": A2, "framing": framing,
           "B0_pairs": cB0, "B0": B0, "B1_pairs": cB1, "B1": B1, "B2_pairs": cB2, "B2": B2,
           "decision": decision, "borderline_counts": border,
           "G_star_counts": A.G_star.value_counts().to_dict(),
           "mc_replay_min_spearman": float(rp.spearman_replay_vs_tier1.min()),
           "mc_replay_max_abs_diff": float(rp.max_abs_diff_u_topk_instability.max()),
           "det_top10_match_alt1_min": float(rp.det_top10_match_alt1.min())}
json.dump(verdict, open(g2path("verdict.json"), "w"), indent=2, default=str)
print(json.dumps(verdict, indent=2, default=str))
if verdict["mc_replay_min_spearman"] < 0.99:
    print("NOTE: the MC passes were not replayed exactly (deviation to log); the MC-mean lists are still valid MC means.")

# ---------- 4. figures ----------
lab = [f"{d[:12]}/{b}" for d, b in zip(A.dataset, A.backbone)]; xx = np.arange(len(A)); w = 0.38
fig, ax = plt.subplots(figsize=(13, 4))
ax.bar(xx - w / 2, A.rho_mc_B, w, label=f"{G2_PRED} (MC)", color="#2f5d8a")
ax.bar(xx + w / 2, A.rho_G_B, w, label="best geometry signal G* (chosen on half A)", color="#c07a2c")
ax.plot(xx, A.A1_partial, "k^", label="partial rho of MC given G* and controls")
ax.axhline(0.15, ls=":", color="#52514e", lw=1); ax.axhline(0.30, ls="--", color="#52514e", lw=1)
ax.set_xticks(xx); ax.set_xticklabels(lab, rotation=45, ha="right", fontsize=7); ax.set_ylabel("Spearman with Dis@10 (half B)")
ax.legend(fontsize=8, frameon=False); plt.tight_layout(); plt.savefig(g2path("fig_testA.png"), dpi=150); plt.show()

fig, axes = plt.subplots(3, 5, figsize=(16, 8))
for k_, (ds, bb) in enumerate([(d, b) for b in BACKBONES for d in DATASETS]):
    ax = axes.flat[k_]; Rr, Rt, R100 = figB[(ds, bb)]
    ax.hist(Rr, bins=30, color="#b6b5b0"); ax.axvline(Rt, color="#2f5d8a", lw=2, label="targeted 20%")
    ax.set_title(f"{ds} / {bb}\nR(100%) = {R100:+.4f}", fontsize=8); ax.tick_params(labelsize=7)
    ax.set_xlabel("reduction in mean Dis@10", fontsize=7)
axes.flat[0].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(g2path("fig_testB.png"), dpi=150); plt.show()
print("outputs ->", OUT_DIR)
