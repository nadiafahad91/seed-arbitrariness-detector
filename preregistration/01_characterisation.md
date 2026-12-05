# Pre-registration: Can single-model uncertainty flag seed-induced arbitrariness in sequential recommendation?

Status: DRAFT, awaiting approval. Nothing below has been computed. Date: 19 Nov 2026.

## 1. Question

Retraining a sequential recommender with a different seed changes users' top-10 lists (Rodriguez et al., RecSys 2026). Which users are affected can be measured only by retraining. We ask: does an uncertainty signal from a single trained model (no retraining) predict per-user cross-seed disagreement, beyond what user accuracy and history length already explain?

Novelty check (Gate 0, 19 Nov 2026): Rodriguez et al. (arXiv 2609.02499) measure list agreement across seeds but do not break it down by user and do not link it to uncertainty. RLS (arXiv 2201.12686) links instability to low accuracy under data perturbation, not seeds, and not uncertainty. Barrainkua and Malagón (arXiv 2611.15705) study the Rashomon set in score-based ranking for fairness, not sequential recommenders or uncertainty. The CEUR Vol-3924 paper mitigates variance with ensembles. No work found that tests whether single-model uncertainty predicts which users receive arbitrary lists.

## 2. Material (already on Drive, no training)

- 15 pairs: 5 datasets (ML-1M, Video_Games, Musical_Instruments, Industrial_and_Scientific, Baby_Products) x 3 backbones (SASRec, GRU4Rec, DAE).
- 5 seeds per pair: 42, 1, 2, 3, 4 (`gate1b_model_{ds}_{bb}_seed{s}.pt`). Gate 1 seed 0 weights were not saved and are not used.
- Per-user signals per seed from `gate1b_tier1_{ds}_{bb}_seed{s}.pkl` (MC-dropout and deterministic signals, rank_cf, hist_len).
- Only new computation: deterministic (dropout off) top-10 list per user per seed, using the Gate 1b `rank_users` scoring path (history items masked, test-time history = train + valid). Requires the T4 for inference only.

## 3. Variables

- Reference seed r. Primary: r = 42.
- Outcome, per user: Dis@10(u) = 1 minus the mean pairwise Jaccard@10 over the 6 pairs formed by the 4 non-reference seeds. The reference model is excluded from the outcome to avoid shared-model leakage.
- Primary predictor (fixed in advance): `u_topk_instability` of the reference model (1 minus mean Jaccard of top-20 between the deterministic list and 20 MC-dropout passes).
- Secondary predictors (reported, not used for the decision): the other 4 u_* signals and the 3 d_* signals.
- Controls: log(hist_len) and log(rank_cf) of the reference model. rank_cf uses the label, so it is an oracle accuracy control (conservative: it removes more than a deployable control would).
- Split: half B = the Gate 1 split (`np.random.default_rng(42).random(n) >= 0.5`). All criteria are evaluated on half B only. Half A is not used (no fitting is involved in the primary analysis).
- CIs: user-level bootstrap, 1,000 resamples, seed 42.

## 4. Criteria (per pair, then counted over 15 pairs)

- C0 (descriptive, not gating): median Dis@10 on half B, reported per pair.
- C1 (association): Spearman rho(primary predictor, Dis@10) >= 0.30 and bootstrap 95% CI lower bound > 0. Pass if met in >= 10 of 15 pairs.
- C2 (beyond accuracy): partial Spearman (rank-transform all variables, residualize predictor and outcome on the two controls by OLS, correlate residuals) >= 0.15 and CI lower bound > 0. Pass if met in >= 10 of 15 pairs.
- C3 (reference robustness): repeat C1 and C2 with each of seeds 1 to 4 as reference (outcome then uses the remaining 4 seeds). Pass if, for each of C1 and C2, the 15-pair pass count is >= 10 for at least 4 of the 5 references.
- C4 (actionability, secondary, not gating): AUROC of the primary predictor for flagging the top 20% of Dis@10 users on half B; reported per pair.

## 5. Decision rule

- C1, C2, C3 pass: GO. Alternative 1 becomes a full analytical paper: single-model uncertainty as a retraining-free detector of arbitrary recommendations, with C4 and the secondary signals as supporting analysis.
- C1 passes, C2 fails: STOP. The signal only restates that inaccurate users are unstable, which RLS already shows.
- C1 fails: STOP. Close alternative 1.
- C1 and C2 pass, C3 fails: report as fragile; no paper on this alone.

## 6. Outputs (Drive folder `pcr_rec_gate1b`, prefix `alt1_`)

- `alt1_top10_{ds}_{bb}_seed{s}.npy` (top-10 item ids per user)
- `alt1_users.tsv` is not written (size); per-pair results only:
- `alt1_pairs.tsv`: pair x reference seed, with C0 to C4 values and CIs
- `alt1_signals.tsv`: secondary predictors, rho and partial rho per pair (reference 42)
- `alt1_verdict.json`
- `alt1_fig_scatter.png` (binned Dis@10 vs predictor deciles, 15 panels), `alt1_fig_counts.png`

## 7. Deviation log

(empty)
