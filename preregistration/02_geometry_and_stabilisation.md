# Pre-registration, Gate 2: Is the arbitrariness detector more than score geometry, and can it be acted on?

Status: DRAFT, awaiting approval. Nothing below has been computed. Date: 19 Nov 2026.
Builds on Gate 1 of alternative 1 (verdict GO: C1, C2, C3 passed 15 of 15 at every reference seed).

## 1. Novelty check (19 Nov 2026)

- Margin at the top-K cutoff: Decoupled Learning and Selection in Slate Recommendation (RecSys 2026, arXiv 2609.29453) bounds top-K flip probability by the anchor gap under injected Gaussian score noise. It uses ALS and a two-tower scorer, not sequential recommenders, does not test the gap as a predictor of change across real retrained seeds, and does not use MC-dropout. Overlap: theoretical motivation for Test A; not the empirical question.
- Ensembling against churn: well documented (Black et al., selective ensembles, 2111.08230; churn literature 2102.03349, 2402.07745). All apply ensembling to every input or abstain; none targets a budgeted subset flagged by a single-model detector, and none studies sequential recommenders.
- Conclusion: both tests are open for sequential recommendation; Test B is the more incremental one.

## 2. Material

Same 15 pairs and 5 seeds (42, 1, 2, 3, 4) and the same half A / half B split. New inference only (T4), no training:
- Per user, per seed: deterministic top-50 item ids and logits (dropout off).
- Per user, per seed: top-10 of the MC-dropout mean probability (20 passes, torch seed = model seed), the same passes that define u_topk_instability.
- Existing: alt1_top10 lists, tier1 pickles (signals, rank_cf, hist_len).

## 3. Test A: MC uncertainty versus deterministic score geometry

Deterministic geometry signals, reference model, one pass (higher = predicted less stable):
- g_gap10_raw = -(s10 - s11), logits
- g_gap10_norm = -(s10 - s11) / (s1 - s50)
- g_top20_flat = -(s1 - s20) / (s1 - s50)
- d_entropy (existing)

Selection on half A: for each pair, the deterministic signal with the highest Spearman rho against Dis@10 on half A is the "best geometry" signal G*. Outcome Dis@10 as in Gate 1 (reference 42, outcome from seeds 1 to 4).

Criteria on half B (bootstrap 1,000, user level, seed 42):
- A1 (MC adds information): partial Spearman of u_topk_instability with Dis@10, controlling for G*, log(hist_len), log(rank_cf), >= 0.15 with CI lower bound > 0, in >= 10 of 15 pairs.
- A2 (geometry alone is a usable detector): Spearman rho(G*, Dis@10) >= 0.30 with CI lower bound > 0, in >= 10 of 15 pairs.
- A3 (descriptive): paired bootstrap of rho(u_topk_instability) minus rho(G*), and AUROC of each for the top 20% of Dis@10.

Framing decided by Test A:
- A1 passes: the paper's claim is that model uncertainty carries information about arbitrariness beyond score geometry.
- A1 fails, A2 passes: the claim becomes a zero-cost, single-pass detector; MC-dropout is reported as not needed.
- Both fail: impossible given Gate 1 (u_topk_instability already passes C1), so this branch signals a bug; stop and audit.

## 4. Test B: targeted stabilization at a fixed budget

Each seed's system is deployed independently. For a policy P and budget 20%:
- Flag the 20% of users with the highest u_topk_instability of that seed's model.
- Flagged users receive the MC-mean top-10 of that model; all others keep the deterministic top-10.
- Comparators: random 20% flagged (1,000 draws, seed 42), all users MC-mean (100%), no stabilization (0%).
- Upper bound (descriptive): disjoint 2-seed ensembles, {42, 1} versus {2, 3}, mean-probability top-10.

Outcome: mean Dis@10 over all 10 seed pairs among the 5 seeds, on half B, per policy. Reduction R(P) = Dis(0%) - Dis(P).

Criteria on half B:
- B0 (stabilization works at all): R(100%) > 0 with paired bootstrap CI lower bound > 0, in >= 10 of 15 pairs. If B0 fails, Test B stops here and B1, B2 are not evaluated.
- B1 (targeting beats random): R(targeted 20%) / median R(random 20%) >= 1.5, and targeted R above the 97.5th percentile of the random draws, in >= 10 of 15 pairs.
- B2 (no accuracy cost): mean NDCG@10 of the targeted policy minus no stabilization >= -1% relative, in >= 10 of 15 pairs (mean over the 5 seeds).
- B3 (descriptive): share of R(100%) captured at 20%; ensemble upper bound.

## 5. Decision rule

- Test A passes in either framing (A1 or A2) and Test B passes B0, B1, B2: GO, full paper with detection and action.
- Test A passes, Test B fails: GO, analytical paper (characterization and detection); Test B is reported as a negative result.
- Any criterion borderline (within 1 pair of its threshold): reported as such, no reframing after seeing the data.

## 6. Outputs (Drive folder pcr_rec_gate1b, prefix alt1g2_)

alt1g2_top50_*.npz, alt1g2_mctop10_*.npy, alt1g2_testA.tsv, alt1g2_testB.tsv, alt1g2_verdict.json, alt1g2_fig_testA.png, alt1g2_fig_testB.png. Drive only, no /content, no zip.

## 7. Deviation log

(empty)
