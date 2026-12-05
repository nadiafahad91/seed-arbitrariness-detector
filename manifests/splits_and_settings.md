# Splits and fixed settings

- Datasets: ML-1M (GroupLens); Amazon Reviews 2023 5-core, official `last_out_w_his` splits (Video_Games, Musical_Instruments, Industrial_and_Scientific, Baby_Products); Amazon Beauty 2014 5-core (`reviews_Beauty_5.json.gz`, McAuley et al.).
- Leave-one-out by time: last interaction = test, previous = validation, earlier = training. ML-1M and Beauty are split from timestamps with a stable sort.
- User halves: users sorted by id; `half_B = np.random.default_rng(42).random(n_users) >= 0.5`. Half A: every label-dependent choice and fit. Half B: evaluation only.
- Ranking: all items scored; items of the history (training sequence + validation item) masked to -1e9 before top-k, softmax and ranks.
- Seeds: one integer controls `random`, `numpy`, `torch` (initialisation, data order, dropout) and a dedicated `torch.Generator` for BERT4Rec cloze masks. Source decomposition uses separate seeds per source in deterministic mode.
- Model: embedding 64, dropout 0.2, 2 Transformer layers / 2 heads (SASRec, BERT4Rec), 1 GRU layer (GRU4Rec), mean-pool + 2-layer MLP (DAE = MeanPool); full-softmax cross-entropy; Adam lr 1e-3; batch 128 (111 for Baby_Products); max length 200 (ML-1M) / 50; early stopping on validation NDCG@10 of 5,000 fixed users, patience 10 (ML-1M) / 5, at most 200 epochs.
- MC dropout: `model.train()` at inference, dropout 0.2, `torch.manual_seed(model seed)` before the passes; U_5 and U_20 are prefixes of the same 20 passes; top-20 Jaccard against the deterministic top-20.
- Detectors: LightGBM 300 trees, learning rate 0.05, 31 leaves, min_child_samples 50, random_state 42, no tuning. H_T: within-dataset percentile ranks (mid-rank), at most 50,000 users per source dataset drawn with seed 42.
- Bootstrap: 1,000 resamples of half-B users, `default_rng(42)`; "beats" = 95% interval of the paired difference above 0.
