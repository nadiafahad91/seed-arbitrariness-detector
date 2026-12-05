# Gate 1b Pre-registration: Uncertainty-Gated Escalation in Two-Stage Recommendation Cascades

**Status:** FROZEN, approved by Ammar on 17 Nov 2026 (13:35, Baghdad time). Any later change is logged as a deviation with its reason.
**Target:** Q2 journal paper. The criteria below decide whether that target is kept or downgraded.
**Framing:** two-stage cascades in general (Tier-1 sequential CF model, closed-candidate Stage-2 re-ranker). No LLM component (Gate 2 closed that line).

## 1. Questions

- **Q1 (robustness):** Do the Gate 1 findings hold across random seeds?
- **Q2 (real cascade):** With a real, trained Stage-2 re-ranker (not the perfect upper bound), is escalating the most uncertain requests still worse than random escalation?
- **Q3 (constructive, secondary):** Does a recall-aware policy (certain-first, or post-hoc deferral in the sense of Jitkrittum et al., NeurIPS 2023) beat random escalation with the real Stage 2?

## 2. Fixed setup (unchanged from Gate 1)

- Datasets: ML-1M, Amazon 2023 5-core Video_Games, Musical_Instruments, Industrial_and_Scientific, Baby_Products.
- Tier-1 models: SASRec, GRU4Rec, DAE. Same hyperparameters, data loaders, splits and MC-dropout signals as Gate 1. 15 pairs.
- Leave-last-two-out: training positions up to n-2, validation item n-1, test item n.
- Users split into half A (development, selection) and half B (evaluation, used once), same split as Gate 1.
- Candidate set: Tier-1 top-K. Primary K = 20; K in {10, 50, 100} reported as secondary, descriptive only.
- Primary budget b = 20% of requests escalated; b in {10%, 30%} secondary.

## 3. Part 1: seed robustness (Q1)

- Seeds: S = 5 (the original Gate 1 run as seed 0, plus seeds 1 to 4). Seeds change model initialisation, minibatch order and dropout masks. Data splits stay fixed.
- Per seed, apply the Gate 1 criteria at K = 20 on half B: (c1) best MC-dropout AUROC for "target outside top-K" >= 0.60; (c2) no uncertain-first signal above the random band; (c3) certain-first above the random band. A pair passes for a seed if all three hold.
- Random band: 95% interval of the random-escalation share from 1,000 random escalation orders (as in Gate 1).

**Criterion P1 (primary):** pass count >= 12 of 15 pairs in at least 4 of 5 seeds.
**Criterion P2:** uncertain-first below the random band in >= 95% of the 300 settings (60 settings x 5 seeds).
**Reported regardless:** per-pair AUROC as seed mean with 95% t-interval (4 df); per-seed pass counts; seed-to-seed spread of every share.

## 4. Part 2: real Stage-2 re-ranker (Q2, Q3)

### 4.1 Stage-2 model

- LightGBM with the LambdaRank objective over the Tier-1 top-K candidates of each request.
- Features per (request, candidate): Tier-1 score and rank; MC-dropout mean and variance of the candidate score; candidate log popularity (training counts); candidate recency (time since its last training interaction); transition count from the user's last item to the candidate; mean cosine similarity between the candidate and the last 5 history items (Tier-1 item embeddings); user history length; score and rank of the candidate under a second Tier-1 model of the same seed (SASRec uses GRU4Rec, GRU4Rec uses SASRec, DAE uses SASRec).
- Training data: validation positions (target n-1, Tier-1 input up to n-2) of all users. These targets are never seen by Tier-1 training. Requests whose target is outside top-K carry no positive and are dropped from Stage-2 training only.
- Hyperparameters: fixed grid of 8 configurations (num_leaves in {15, 63}, learning_rate in {0.05, 0.1}, n_estimators in {200, 500}), chosen by NDCG@10 on half A test positions. Evaluated once on half B.

### 4.2 Stage-2 sanity criterion

**S0:** full escalation (Stage 2 on every request) improves NDCG@10 over Tier 1 on half B, with the 95% paired bootstrap CI over users (1,000 resamples) above zero. A pair is *eligible* for the routing analysis if S0 holds in >= 3 of 5 seeds.

### 4.3 Escalation policies (all at the same budget b)

1. Random: 1,000 random draws; reported as median and 95% band.
2. Uncertain-first: the MC-dropout signal chosen on half A (highest AUROC there).
3. Certain-first: the same signal, reversed.
4. Learned router (Gate 1 version): predicts perfect-re-ranker gain; trained on half A.
5. Post-hoc deferral (Jitkrittum et al. style): GBDT on Tier-1 output features (top-10 sorted probabilities, entropy, MC-dropout signals, history length) predicting the realised Stage-2 gain in NDCG@10; trained on validation positions.
6. Oracle (realised gain known): upper bound only.

**Outcome:** system NDCG@10 at budget b minus Tier-1 NDCG@10 (ΔNDCG), on half B, with 95% paired bootstrap CI.
**Mechanism (reported always):** share of escalated requests whose target lies outside top-K, per policy.

### 4.4 Criteria (half B, K = 20, b = 20%, over eligible pairs; a pair counts if it holds in >= 3 of 5 seeds)

**R1 (primary):** uncertain-first ΔNDCG below the random median in >= 80% of eligible pairs, and below the random 2.5th percentile in >= 50% of eligible pairs.
**R2 (secondary):** certain-first or post-hoc deferral above the random 97.5th percentile in >= 50% of eligible pairs.

## 5. Decision rules (fixed now)

| Outcome | Decision |
|---|---|
| P1, S0 (>= 8 eligible pairs) and R1 pass | Keep the Q2 target. R2 decides whether a constructive "recall-aware escalation" claim is made |
| P1 fails | Downgrade to short paper or workshop; report the seed sensitivity as a finding |
| Fewer than 8 eligible pairs (S0) | Downgrade: no real-cascade evidence; the paper rests on the upper bound only |
| R1 fails | Downgrade: anti-targeting is an artefact of the perfect re-ranker; report that honestly |

All results are reported whatever the outcome. No criterion, threshold, policy or feature changes after half B is opened; any deviation is logged with its reason.

## 6. Outputs

- TSV: `gate1b_seeds.tsv` (per seed, pair, signal, K, criteria), `gate1b_stage2.tsv` (per seed, pair: S0, ΔNDCG and CI per policy and budget, mechanism shares), `gate1b_summary.tsv` (P1, P2, S0, R1, R2 verdicts).
- PNG: AUROC seed spread per pair; ΔNDCG per policy with random band; mechanism shares.
- Outputs written to `/content/gate1b/` and downloaded as a zip (Drive mount unreliable), plus Drive copy if the mount works.

## 7. Compute estimate (Colab T4)

- Part 1: 4 new seeds x about 41 min, about 2.7 h; resumable per pair (Gate 1 code), so it can be split across sessions.
- Part 2: feature extraction and LightGBM on CPU or GPU, estimated 1 to 2 h for 75 (pair, seed) runs.

## 8. Deviation log (added 17 Nov 2026, before any Gate 1b result; D1 to D3 approved by Ammar on 17 Nov 2026, 15:15 Baghdad time)

- **D1, Part 1 random band.** Section 3 states that Gate 1 used 1,000 random draws; the Gate 1 code used 200. Part 1 keeps the Gate 1 analysis code unchanged (200 draws, same generator) so that seed 0 is reproduced exactly. Part 2 keeps 1,000 draws.
- **D2, seed 0 in Part 2.** Gate 1 did not save model weights. Part 2 uses a retrain with the Gate 1 seed (42) as its first seed; Part 1 keeps the original Gate 1 run as seed 0. The retrain is reported only as a reproducibility check.
- **D3, K in Part 2.** Part 2 runs at K = 20 only; the other values of K are reported for Part 1 only (compute).
- **Clarifications C1 to C8** (implementation of the frozen wording) are listed at the top of `pcr_rec_gate1b.ipynb`.
