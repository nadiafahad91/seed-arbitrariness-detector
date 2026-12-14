# Pre-registration 08: outcome-seed sensitivity and audit exports (second revision)

Date: 13 December 2026. Written before any quantity below was computed.
Status: DRAFT, awaiting approval. Approved and frozen 13 December 2026, before any quantity was computed.

## Motivation

Reviewer 2 (second round) notes that three of the four partitions of Section 5.6 reuse the same five outcome
seeds (42 and 1 to 4), so the partitions establish robustness to the reference model but not across
independent samples of outcome models. This analysis varies the outcome models while the reference model is
held fixed, using only models that are already trained.

## Setting

- Five datasets (ML-1M, Video_Games, Musical_Instruments, Industrial_and_Scientific, Baby_Products), four
  backbones (SASRec, GRU4Rec, MeanPool, BERT4Rec): 20 pairs.
- Reference model seed 5 and P2 partner seed 6, as in Section 5.5. Signals S1 to S8 and MC5 are those of
  the reference model and do not change.
- The eight remaining seeds {42, 1, 2, 3, 4, 7, 8, 9} supply the outcome models.
- Half A for fitting, half B for evaluation (`np.random.default_rng(42).random(n) >= 0.5`).

## Outcome samples

1. All 56 five-seed subsets of the eight remaining seeds. One of them, {42, 1, 2, 3, 4}, is the published
   setting and serves as a check.
2. Two disjoint four-seed sets, {42, 1, 2, 3} and {4, 7, 8, 9}, which share no outcome model.

For each sample the label is Dis@10 (Eq. (2)) over its outcome models.

## Quantities

For each sample and pair, on half B: Spearman correlation with the label of H (LightGBM on S1 to S8 and MC5,
fitted on half A of the same pair), L (LightGBM on S1 to S8), MC5 and P2; the differences H − MC5, H − L and
H − P2. For the two disjoint sets also H_T (fitted on the other four datasets of the same backbone with the
same outcome seeds, Section 3.4 recipe) and paired bootstrap intervals (1,000 user resamples, seed 42).

Reported: over the 56 subsets, the minimum, median and maximum of the median (over the 20 pairs) of each
difference, and the minimum number of pairs, over subsets, in which H beats each baseline.

## Criteria (fixed now)

- C1: in every one of the 56 subsets, H beats MC5, L and P2 in at least 18 of the 20 pairs.
- C2: in each disjoint set, H beats MC5, L and P2 in all 20 pairs, with the lower bound of the paired
  interval above zero in at least 18 of 20 pairs for each comparison.
- C3: in each disjoint set, H_T beats MC5 in at least 17 of the 20 pairs.

Any failure is reported as found, and the claims of Section 5.6 are worded to match.

## Audit exports and checks (descriptive, no criteria)

- Per user, for the setting of Section 5.5: the number of top-10 items shared by every pair of the five
  outcome models (10 columns) and by the reference and P2 models; also for the sixth dataset.
- For every model of the six datasets: exact ties between the logits at ranks 10 and 11, 20 and 21, and 50
  and 51 where available (ties at 50 and 51 are not visible in the stored top-50 lists); users with zero
  spread z_(1) − z_(50); the smallest number of eligible (non-history) items.
- Elapsed time on a T4 GPU at batch size 256 of the serving pass, the five dropout passes, the inference pass
  of the P2 model, and the rank transform and LightGBM prediction of H, L and H_T.
