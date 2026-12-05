# Pre-registration, Gate 3: Replication, a new backbone, stronger baselines, and the source of arbitrariness

Status: DRAFT, awaiting approval. No Gate 3 model has been trained. Date: 20 Nov 2026.
Builds on alternative 1, Gate 1 (C1 to C3 passed) and Gate 2 (A1 and A2 passed, Test B failed), and on the exploratory Gaps 1 to 3.

## 0. Novelty check for W6 (20 Nov 2026)

- Summers and Dinneen (ICML 2021, arXiv 2103.04514): in image classifiers, every single source of nondeterminism, down to a one-bit change of one initial weight, gives about as much model diversity as varying everything. Not studied in recommendation, not at the user level.
- Robust Solutions for Ranking Variability (RobustRecSys workshop at RecSys 2024, CEUR Vol-3924): SASRec on ML-1M only; isolates item-embedding initialization versus the rest of the network initialization; does not isolate data order or dropout, no per-user analysis, no minimal perturbation.
- Rodriguez et al. (RecSys 2026, arXiv 2609.02499) state that they cannot attribute seed variability to a specific mechanism.
- Open: per-source decomposition (initialization, data order, dropout masks, one-bit change, hardware nondeterminism) for sequential recommenders on more than one dataset, whether the same users are affected whatever the source, and whether the single-model detector predicts each source.

## 1. Training (new, all on T4, saved to Drive one model at a time, resumable)

- W1: seeds 5, 6, 7, 8, 9 for SASRec, GRU4Rec, DAE on the 5 datasets (75 models), with the Gate 1b training code unchanged.
- W2: BERT4Rec (bidirectional Transformer, cloze objective, mask probability 0.2, d = 64, 2 layers, 2 heads, dropout 0.2, the same max_len, optimizer, early stopping and validation users as the other backbones) with seeds 42, 1 to 9 on the 5 datasets (50 models). Inference appends a mask token at the last position; the same ranking and MC-dropout code is used.
- W6: ML-1M and Video_Games x SASRec and GRU4Rec (4 combinations), new training code with three separate seeds (init, order, dropout) and deterministic algorithms on (`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`). Per combination, 20 models:
  - BASE: init = order = dropout = 42.
  - NULL: an exact rerun of BASE (sanity check).
  - INIT: init in {1, 2, 3}, order = dropout = 42.
  - ORDER: order in {1, 2, 3}, init = dropout = 42.
  - DROPOUT: dropout in {1, 2, 3}, init = order = 42.
  - BIT: BASE with one initial item-embedding weight changed by one unit in the last place; the weight is drawn with seeds {1, 2, 3}.
  - ALL: init = order = dropout in {1, 2, 3}.
  - HW: BASE rerun 3 times with deterministic algorithms off (hardware nondeterminism only).
- Every new model gets the Gate 1b ranking pass (deterministic top-50 ids and logits, the 8 signals with 20 MC passes, and u_topk_instability after 5 passes stored as `u_topk_instability_T5`).

## 2. Criteria

All on half B (the Gate 1 split), bootstrap 1,000 at user level, seed 42; Dis@10 = 1 minus the mean pairwise Jaccard@10 among the outcome models; predictor = u_topk_instability of the reference model; C1, C2, A1 defined exactly as in Gates 1 and 2 (rho >= 0.30, partial rho >= 0.15, each with CI lower bound > 0; A1 controls for G*, chosen on half A from the same four geometry signals).

W1, replication on unseen seeds (primary):
- Reference seed 5, outcome seeds 6 to 9. C1, C2, A1 each pass if met in >= 10 of 15 pairs.
- Descriptive: reference 42 with the outcome over all 9 other seeds (36 pairs), per-pair rho and median Dis@10.

W2, new backbone (primary):
- BERT4Rec, reference 42, outcome seeds 1 to 4: C1, C2, A1 each pass if met in >= 4 of 5 datasets.
- Repeated with reference 5, outcome 6 to 9 (reported, same threshold).
- Descriptive quality check: BERT4Rec NDCG@10 versus SASRec and MostPop, reported whatever it is.

W3, a direct two-model baseline (framing):
- Two-model predictor P2(u) = 1 minus Jaccard@10 between seeds 42 and 1; MC5(u) = u_topk_instability_T5 of seed 42 (for the old models, from the Gap 3 replay). Outcome Dis@10 over seeds 5 to 9 (10 pairs, no model shared with either predictor). 20 pairs (15 + 5 BERT4Rec).
- "MC5 competitive" if rho(MC5) >= 0.9 x rho(P2) in >= 14 of 20 pairs; "MC5 better" if the paired bootstrap CI of rho(MC5) minus rho(P2) is above 0 in >= 14 of 20 pairs. Otherwise the paper states that one retrain is the better detector and MC5 is the cheaper one.

W4, outcome-metric robustness (framing):
- C1 recomputed with the outcome measured as AO@10, Jaccard@5 and Jaccard@20 (reference 42, outcome 1 to 4, 15 pairs, from the Gate 2 top-50 lists). Passes for a metric if >= 10 of 15.

W5, pooled estimates (framing):
- DerSimonian-Laird random-effects meta-analysis over the 20 pairs (Fisher z) of the C1 rho, C2 partial rho and A1 partial rho, from the primary analyses of W1 (reference 5) and W2 (reference 42). Report pooled value, 95% CI, 95% prediction interval, I^2. Supports the claim if the pooled CI lower bound exceeds 0.30 (C1) and 0.15 (C2, A1).

W6, source of arbitrariness (framing; per combination, outcomes use only the three variant models of a condition, never BASE):
- W6-0 sanity: NULL reproduces BASE exactly (Dis@10 = 0 for every user). If not, deterministic mode failed: reported, and the single-source conditions are read as "source plus hardware noise".
- W6-a any single source suffices: mean Dis@10 of each of INIT, ORDER, DROPOUT, BIT is >= 0.5 x that of ALL, in >= 3 of 4 combinations (each source tested separately).
- W6-b same users whatever the source: Spearman between per-user Dis@10 of the source and of ALL >= 0.5, in >= 3 of 4 combinations (each source separately).
- W6-c the detector sees every source: rho(u_topk_instability of BASE, Dis@10 of the source) >= 0.30, in >= 3 of 4 combinations (each source separately).
- HW is reported against the same three criteria.

## 3. Decision rule

- W1 and W2 pass (C1, C2, A1): the claims are general across 4 backbones and 10 seeds; write the paper.
- W1 passes, W2 fails: the claims are restricted to SASRec, GRU4Rec, DAE; BERT4Rec is reported as a boundary case; write the paper.
- W1 fails on any of C1, C2, A1: the Gate 1 and 2 results did not replicate on unseen seeds; stop and reassess before any writing.
- W3 to W6 do not change GO or STOP; they decide the wording of the corresponding claims, fixed above.
- A count within 1 of its threshold is reported as borderline; no reframing after seeing the data.

## 4. Outputs (Drive folder pcr_rec_gate1b, prefix gate3_)

Models `gate3_model_*.pt`, ranking files `gate3_tier1_*.pkl` and `gate3_top50_*.npz`, result tables `gate3_W1.tsv` to `gate3_W6.tsv`, `gate3_verdict.json`, figures `gate3_fig_*.png`. Drive only, no /content, no zip. Analysis cells run on CPU after training.

## 5. Deviation log

- From Gate 2 (recorded here): deterministic top-10 lists matched the alternative-1 lists for at least 99.98% of users per model; the residual comes from GPU nondeterminism on tied scores. No effect on any criterion.
