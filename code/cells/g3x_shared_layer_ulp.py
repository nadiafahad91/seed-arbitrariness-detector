# ==== Gate 3, exploratory follow-up (decided after seeing W6): one-bit change in a SHARED layer ====
# Run in the Gate 3 notebook after its first 7 code cells (configuration, Drive, setup, data, models, ranking pass, training).
# Do NOT rerun the W1/W2 and W6 training cells. GPU (T4). 12 models, about 1 hour. Resumable; Drive only.
# W6 changed one item-embedding weight; most items are rare, so the change may sit in a row that is hardly trained.
# Here the one-ULP change goes into the first shared weight matrix every user passes through.
SHARED_PARAM = {"SASRec": "encoder.layers.0.self_attn.in_proj_weight", "GRU4Rec": "gru.weight_ih_l0"}
FLIPPED = [None]

def flip_shared(model, backbone, v):
    W = dict(model.named_parameters())[SHARED_PARAM[backbone]]
    r = np.random.default_rng(v); idx = tuple(int(r.integers(0, n)) for n in W.shape)
    with torch.no_grad():
        old = W[idx].item()
        W[idx] = torch.nextafter(W[idx], torch.tensor(float("inf"), device=W.device))
        new = W[idx].item()
    print(f"    one-ULP change in {SHARED_PARAM[backbone]}{list(idx)}: {old!r} -> {new!r}")
    return {"param": SHARED_PARAM[backbone], "index": list(idx), "old": old, "new": new}

def train_model(D, backbone, seeds, max_epochs, patience, lr=1e-3, bit=None):
    N, L = D["n_items"], D["max_len"]
    if isinstance(seeds, dict):                                    # W6: separate sources
        random.seed(seeds["order"]); np.random.seed(seeds["order"]); torch.manual_seed(seeds["init"])
        model = MODELS[backbone](N, L).to(DEVICE)
        if bit is not None:
            FLIPPED[0] = flip_shared(model, backbone, bit)
        torch.manual_seed(seeds["dropout"])
        mask_gen = torch.Generator().manual_seed(seeds["dropout"])
    else:                                                          # W1, W2: Gate 1b seeding, unchanged
        random.seed(seeds); np.random.seed(seeds); torch.manual_seed(seeds)
        model = MODELS[backbone](N, L).to(DEVICE)
        mask_gen = torch.Generator().manual_seed(seeds)
    batch = int(min(128, max(16, 2e8 // (L * N))))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr_users = [u for u in D["users"] if len(D["train_seq"][u]) >= 2]
    val_users = random.Random(SPLIT_SEED).sample(D["users"], min(5000, len(D["users"])))   # fixed, as Gate 1b
    best, best_state, bad, log = -1.0, None, 0, []
    for ep in range(max_epochs):
        model.train(); random.shuffle(tr_users); t0 = time.time()
        for b in range(0, len(tr_users), batch):
            if backbone == "BERT4Rec":
                seqs = [D["train_seq"][u][-L:] for u in tr_users[b:b + batch]]
                inp, m, lab = bert_batch(seqs, L, N, mask_gen)
                inp, m, lab = inp.to(DEVICE), m.to(DEVICE), lab.to(DEVICE)
                loss = F.cross_entropy(model.scores(model.encode(inp)[m]), lab)
            else:
                seqs = [D["train_seq"][u][-(L + 1):] for u in tr_users[b:b + batch]]
                inp = left_pad([s[:-1] for s in seqs], L).to(DEVICE)
                tgt = left_pad([s[1:] for s in seqs], L).to(DEVICE)
                keep = tgt > 0
                loss = F.cross_entropy(model.scores(model(inp)[keep]), tgt[keep] - 1)
            opt.zero_grad(); loss.backward(); opt.step()
        nd = valid_ndcg(model, D, val_users); log.append(nd)
        print(f"  epoch {ep:3d} valid NDCG@10 {nd:.4f} ({time.time() - t0:.0f}s)")
        if nd > best:
            best, bad = nd, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, len(log)


from scipy.stats import rankdata
def _jac(a, b):
    inter = (a[:, :, None] == b[:, None, :]).sum((1, 2)); return inter / (2 * a.shape[1] - inter)
def _top10(tag):
    with np.load(g3(f"top50_{tag}.npz")) as z: return z["ids"][:, :10].copy()
def _readpk(p): return pd.read_pickle(p)

rows = []
for ds in W6_DATASETS:
    D = None
    for bb in W6_BACKBONES:
        for v in W6_VARIANTS:
            tag = f"w6_{ds}_{bb}_BITL{v}"
            if exists(g3(f"model_{tag}.pt")): continue
            if D is None: D = load_dataset(ds)
            print(f"--- {ds} / {bb} / BITL{v} (deterministic)")
            set_determinism(True)
            fit_rank_save(D, ds, bb, dict(init=42, order=42, dropout=42), tag=tag, rank_seed=42, with_mc=False, bit=v)
            meta = safe_call(lambda p: json.load(open(p)), g3(f"meta_{tag}.json")); meta["flip"] = FLIPPED[0]
            safe_call(save_json, meta, g3(f"meta_{tag}.json"))
            set_determinism(False)
        base = safe_call(_top10, f"w6_{ds}_{bb}_BASE")
        L = {v: safe_call(_top10, f"w6_{ds}_{bb}_BITL{v}") for v in W6_VARIANTS}
        A = {v: safe_call(_top10, f"w6_{ds}_{bb}_ALL{v}") for v in W6_VARIANTS}
        cf = safe_call(_readpk, g3(f"tier1_w6_{ds}_{bb}_BASE.pkl")).reset_index(drop=True)
        hB = np.random.default_rng(SPLIT_SEED).random(len(cf)) >= 0.5
        pr = [(i, j) for n, i in enumerate(W6_VARIANTS) for j in W6_VARIANTS[n + 1:]]
        dl = (1 - np.mean([_jac(L[i], L[j]) for i, j in pr], 0))[hB] if pr else np.zeros(hB.sum())
        da = (1 - np.mean([_jac(A[i], A[j]) for i, j in pr], 0))[hB] if pr else np.zeros(hB.sum())
        u = cf.u_topk_instability.values[hB]
        sp = lambda x, y: float(np.corrcoef(rankdata(x), rankdata(y))[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else float("nan")
        rows.append({"dataset": ds, "backbone": bb, "param": SHARED_PARAM[bb],
                     "share_users_differ_from_BASE": float(np.mean([(L[v] != base).any(1)[hB].mean() for v in W6_VARIANTS])),
                     "mean_dis10_BITL": float(dl.mean()), "mean_dis10_ALL": float(da.mean()),
                     "ratio_to_ALL": float(dl.mean() / da.mean()) if da.mean() > 0 else float("nan"),
                     "rho_with_ALL": sp(dl, da), "rho_detector": sp(u, dl)})
        print(f"  {ds:12s} {bb:8s} | users differing from BASE {rows[-1]['share_users_differ_from_BASE']:.2%} | "
              f"Dis@10 BITL {dl.mean():.3f} vs ALL {da.mean():.3f} | rho with ALL {rows[-1]['rho_with_ALL']:.3f} | "
              f"detector {rows[-1]['rho_detector']:.3f}")
    del D; gc.collect()
res = pd.DataFrame(rows); safe_call(res.to_csv, g3("x_bitl.tsv"), sep="\t", index=False)
print("outputs ->", g3("x_bitl.tsv"))
