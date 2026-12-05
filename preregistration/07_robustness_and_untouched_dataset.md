# Revision analyses for IJIES Paper 20268152: pre-registration

Registered 5 December 2026, before any of the analyses below is run. All analyses except R7 read only files already on Drive (`pcr_rec_gate1b`). R7 trains new models on a dataset never used before. Every result is reported whatever it shows.

Fixed throughout: half B = `np.random.default_rng(42).random(n) >= 0.5`; detector settings as in Gate 6 (LightGBM, 300 trees, learning rate 0.05, 31 leaves, at least 50 per leaf, random_state 42); bootstrap 1,000 resamples of half-B users; Dis@10 = 1 minus the mean pairwise Jaccard@10 over the outcome models.

## R1. Percentile population of the transferred detector (Reviewer 1 point 1; Reviewer 2 point 1)

Gate 6 as run: source features and labels were ranked over all users of each source dataset, up to 50,000 users were sampled from all of them, and target features (no labels) were ranked over all target users.

Two variants, Gate 6 partition (reference 5, P2 6, outcomes 42 and 1 to 4), 20 pairs:
- **R1a strict split:** source ranks computed within half A of each source dataset and the 50,000-user sample drawn from half A only; target features ranked against half A of the target (half A is the reference population; each half-B user is placed on half A's empirical distribution).
- **R1b fixed reference:** sources as in Gate 6; target half-B users placed on the target half-A distribution, so no half-B user influences another half-B user's input (simulates scoring users as they arrive against a fixed historical population).

Reported: median Spearman of H_T, pairs where H_T beats MC5 (CI above 0). Robustness holds if the median is within 0.02 of Gate 6 (0.76) and H_T beats MC5 in at least 14 of 20 pairs, for each variant.

## R2. Repeated partitions and flag agreement (Reviewer 2 point 3; Reviewer 1 summary)

Four partitions with distinct reference models: A (reference 42, P2 1, outcomes 5 to 9), B (5, 6, 42 and 1 to 4; Gate 6), C (7, 6, 42 and 1 to 4), D (9, 8, 42 and 1 to 4). For each partition and pair: H, L, MC5, P2 and H_T as in Gate 6.

Reported: per partition, median Spearman of each detector and the number of pairs with H minus MC5, H minus L and H minus P2 CI above 0; across partitions, the spread (min, max) of the median improvement; agreement of top-20% flags of H between partitions (Jaccard of flagged half-B sets, median over pairs). The H advantage is considered to recur across retraining if each of the three comparisons has CI above 0 in at least 14 of 20 pairs in every partition.

## R3. Precision at the flagging budget and cost-matched alternatives (Reviewer 2 points 5 and 6)

Partition B, half B, flag budget 20%. Because the flagged set and the true top-20% set have the same size, precision equals recall; both are reported as one number with a bootstrap CI, beside the random rate 0.20, per pair and per dataset.

Detectors: H, H_T, MC5, P2, S2 (label-free popularity rule), L_T (LightGBM on ranked cheap signals, trained on the same source data as H_T), and **MH** (ordinary least squares on ranked S1, S2, S5, S6 and S7, the margin-plus-history model), both in domain (half A) and transferred. Reported also: Spearman of each. The tree ensemble is considered to add value if H_T beats MH_T (CI above 0) in at least 14 of 20 pairs.

## R4. Accuracy equivalence of the seed-trained models (Reviewer 2 point 4)

For every pair, test NDCG@10 of each of the ten seeds. Tolerance, fixed now: two seeds are accuracy-equivalent if their NDCG@10 differ by at most 2% of the pair's mean NDCG@10. Reported: per-seed NDCG range and coefficient of variation; share of the 45 seed pairs that are equivalent; mean Dis@10 over equivalent seed pairs versus all seed pairs. The disagreement result persists under the tolerance if the equivalent-pair mean is at least 90% of the all-pair mean in at least 18 of the pairs that have any equivalent seed pair.

## R5. Descriptive checks (Reviewer 1 points 3, 4, 6 and 8)

- **Intersection size:** for all 45 seed pairs, the number of shared items between the two top-10 lists per user; reported as mean and median over users, then median over seed pairs, per pair and overall.
- **Single-reference deciles:** Dis@10 by decile of U_20 of one reference model, characterisation seeds (BERT4Rec reference 42 with outcomes 1 to 4; others reference 5 with outcomes 6 to 9).
- **Boundary cases:** share of users whose test item is already in their history (it is masked and can never be retrieved); share of users with zero score spread in S7 and S8.
- **Perturbation counts:** number of users changed and denominator for every single-weight perturbation already run (from the Gate 3 files).

## R6. Sensitivity of pooled results (Reviewer 2 point 3)

Median Spearman of H (partition B) and the random-effects pooled correlation of U_20 recomputed leaving out each dataset and each backbone in turn.

## R7. Untouched cohort: a sixth dataset (Reviewer 2 point 2)

Dataset: Amazon Beauty, 2014 release, 5-core (McAuley et al.), never used in any earlier gate. Same preprocessing, split and training as the other Amazon datasets. Four backbones; seeds: reference 5 (with MC dropout, 20 passes), P2 6, outcomes 42 and 1 to 4. The detector specification is frozen as published: H trained on Beauty half A; H_T trained on the five original datasets (Gate 6 recipe) and applied to Beauty with no Beauty labels, in both the Gate 6 ranking and the fixed-reference ranking (R1b).

Criteria (four backbones): confirmed if H beats MC5 (CI above 0) in at least 3 of 4 backbones **and** H_T beats MC5 (CI above 0) in at least 3 of 4. Also reported: H minus L, H minus P2, median Dis@10, test NDCG@10 per seed.
