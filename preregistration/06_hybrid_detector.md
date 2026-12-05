# Pre-registration, Gate 6: A hybrid detector, confirmed on a fresh reference and transferred across datasets

Status: DRAFT, awaiting approval. No Gate 6 quantity has been computed. Date: 23 Nov 2026.
Motivation (exploratory, Gate 5): LightGBM on the 8 cheap signals plus MC5 reached a median rho of 0.78, above every pre-registered predictor. This gate tests that finding on data never used in that role, and tests whether it transfers to an unseen dataset without retraining labels. No training of recommenders; CPU only.

## 1. Detectors

- H (hybrid): LightGBM regressor on S1 to S8 (Gate 5 definitions) plus MC5. Settings fixed as Gate 5: 300 trees, learning rate 0.05, 31 leaves, min_child_samples 50, seed 42. No tuning.
- Comparators: MC5; L (LightGBM on S1 to S8 only, same settings); P2 (1 minus Jaccard@10 between the reference and one other seed); S2 (history popularity, fixed in advance as the best cheap signal by median in Gate 5).

## 2. Part 1: within dataset, fresh reference

- Pairs: 20 (5 datasets x SASRec, GRU4Rec, DAE, BERT4Rec).
- Reference model: seed 5 (all features, MC5, P2 = seeds 5 vs 6).
- Outcome: per-user Dis@10 over seeds 42, 1, 2, 3, 4 (10 model pairs). No outcome model is used by any predictor.
- H and L fitted on half A, scored on half B (split as Gate 1). Paired bootstrap, 1,000 user resamples, seed 42.

Criteria (counts over 20 pairs; "beats" = paired bootstrap CI of the rho difference above 0 on half B):
- G6-1: H beats MC5 in >= 14 of 20.
- G6-2: H beats L in >= 14 of 20 (MC5 adds information to the cheap signals).
- G6-3: H beats P2 in >= 14 of 20 (better than one extra retrain).

## 3. Part 2: transfer to an unseen dataset (no labels on the target dataset)

- Same reference (seed 5) and outcome (seeds 42, 1 to 4) as Part 1.
- Each feature and the target are converted to within-dataset percentile ranks, so scales match across datasets.
- For each backbone and each held-out dataset: H_T is fitted on the other four datasets of the same backbone (all their users, at most 50,000 per dataset drawn with seed 42), then scored on half B of the held-out dataset. No outcome from the held-out dataset is used.

Criteria (counts over 20 held-out dataset x backbone cases):
- G6-4: H_T beats MC5 in >= 14 of 20.
- G6-5: H_T beats S2 in >= 14 of 20.
- G6-6 (reported against a threshold): rho(H_T) >= rho(P2) in >= 14 of 20 (point estimates).

## 4. Framing fixed in advance

- Part 1 (G6-1, G6-2) and Part 2 (G6-4, G6-5) pass: the paper proposes a transferable hybrid detector, label-free on a new dataset, that beats MC5 and the cheap signals; G6-3 and G6-6 decide whether it is also stated to beat or match one extra retrain.
- Part 1 passes, Part 2 fails: the hybrid detector is proposed for the setting where retraining labels exist; on a new dataset without labels, MC20 or MC5 is the recommendation.
- G6-1 or G6-2 fails: the Gate 5 hybrid result did not replicate; the paper uses the Gate 5 framing (learned predictor with labels, MC20 without) and reports Gate 6 as a failed confirmation.
- A count within 1 of its threshold is reported as borderline; no reframing after seeing the data.

## 5. Stated in advance

- Within-dataset H needs retraining labels (as L in Gate 5). Transferred H_T needs labels only on the source datasets, gathered once.
- The reference is the same seed for features and MC5; the outcome never shares a model with any predictor.

## 6. Outputs (Drive folder pcr_rec_gate1b, prefix gate6_)

gate6_part1.tsv, gate6_part2.tsv, gate6_verdict.json, gate6_fig.png, gate6_cache_*.json. Drive only, no /content, no zip.
