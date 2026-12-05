# Pre-registration, Gate 5: The detector against explicit baselines, in one unified comparison

Status: DRAFT, awaiting approval. No Gate 5 quantity has been computed. Date: 23 Nov 2026.
Builds on Gates 1 to 4 of alternative 1. No training; CPU only (the data are loaded to compute history popularity).

## 1. Question

Which per-user predictor of seed-induced arbitrariness is best, among predictors that need no retraining, when all are scored on the same outcome, users and pairs? Is the MC-dropout detector better than (a) the best single cheap signal and (b) a learned predictor that combines the cheap signals?

## 2. Common setting

- Pairs: 20 (5 datasets x SASRec, GRU4Rec, DAE, BERT4Rec).
- Reference model: seed 42. Every predictor is computed from it, except P2.
- Outcome: per-user Dis@10 over seeds 5 to 9 (10 model pairs). No outcome model is used by any predictor.
- Users: half A (fitting and orientation only), half B (all reported numbers). Split as Gate 1.
- Metrics on half B: Spearman rho with Dis@10; AUROC for the top 20% of Dis@10. Paired bootstrap, 1,000 user resamples, seed 42, for every difference.

## 3. Predictors

Proposed:
- MC5: u_topk_instability after 5 MC-dropout passes (Gap 3 replay for SASRec, GRU4Rec, DAE; stored column for BERT4Rec).
- MC20 (reported): the 20-pass version.

Cheap single signals (one deterministic pass; the sign of each is fixed on half A so that higher means less stable):
- S1 log history length; S2 mean log training popularity of the history items.
- S3 d_entropy; S4 d_one_minus_maxp; S5 d_neg_margin.
- S6 g_gap10_raw; S7 g_gap10_norm; S8 g_top20_flat.
- S* = the one of S1 to S8 with the highest rho on half A, per pair.

Learned cheap predictor:
- L: LightGBM regressor on S1 to S8 (raw values), target Dis@10, fitted on half A, scored on half B. Fixed settings, no tuning: 300 trees, learning rate 0.05, 31 leaves, min_child_samples 50, seed 42.
- Stated in advance: L needs Dis@10 labels, which themselves need several retrained models. L is therefore an upper reference for cheap-signal detectors, not a free one.

Retraining reference:
- P2: 1 minus Jaccard@10 between seeds 42 and 1 (one extra training run).

Reported only (uses the test label): log rank of the test item under seed 42.
Exploratory (reported, not decisive): L+MC5, LightGBM on S1 to S8 plus MC5.

## 4. Criteria (counts over 20 pairs)

- G5-1 (beyond the best cheap signal): rho(MC5) minus rho(S*), paired bootstrap CI lower bound > 0, in >= 14 of 20.
- G5-2a (better than the learned predictor): rho(MC5) minus rho(L), CI lower bound > 0, in >= 14 of 20.
- G5-2b (competitive with the learned predictor): rho(MC5) >= 0.9 x rho(L), in >= 14 of 20.
- G5-2c (learned predictor better): rho(L) minus rho(MC5), CI lower bound > 0, in >= 14 of 20.

## 5. Framing fixed in advance

- G5-1 and G5-2a pass: MC5 is the best retraining-free detector tested; it needs no labels and beats a learned combination of cheap signals.
- G5-1 and G5-2b pass, G5-2a fails: MC5 matches a supervised predictor without needing any retraining labels; this is the main practical argument for it.
- G5-2c passes: the learned predictor is reported as the stronger detector when retraining labels exist; MC5 is the label-free option. The paper states both, and the cost of each.
- G5-1 fails: a single cheap signal is as good as MC5; the paper recommends that signal and reports MC5 as not needed.
- A count within 1 of its threshold is reported as borderline; no reframing after seeing the data.

## 6. Cost column (reported for every predictor)

Forward passes per user at detection time, extra training runs, and whether retraining labels are needed: MC5 (5 passes, 0 runs, no labels); S1 to S8 (0 extra passes, 0 runs, no labels); L (0 extra passes, 0 runs at use, labels from 5 extra runs to fit); P2 (1 pass, 1 extra run, no labels).

## 7. Outputs (Drive folder pcr_rec_gate1b, prefix gate5_)

gate5_pairs.tsv (every predictor x pair: rho, AUROC, CIs of differences), gate5_summary.tsv (counts, medians, cost table), gate5_verdict.json, gate5_fig_compare.png. Drive only, no /content, no zip.
