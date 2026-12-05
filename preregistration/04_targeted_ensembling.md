# Pre-registration, Gate 4: Targeted ensembling of flagged users

Status: DRAFT, awaiting approval. No Gate 4 quantity has been computed. Date: 22 Nov 2026.
Builds on Gates 1 to 3 of alternative 1. Uses only models already trained (inference only, T4).

## 1. Question

A true ensemble of independently seeded models makes lists more stable across retraining, but multiplies serving cost. Does serving the ensemble only to the users flagged by the single-model detector capture a large share of the stability gain at a fraction of the extra serving cost, without losing accuracy?

## 2. Design

- Pairs: 20 (5 datasets x SASRec, GRU4Rec, DAE, BERT4Rec), all with 10 trained seeds.
- Three independent deployments per pair, each with M = 3 models: X = {42, 1, 2}, Y = {3, 4, 5}, Z = {6, 7, 8} (seed 9 unused). The base model of each deployment is its first seed (42, 3, 6).
- Ensemble list = top-10 of the mean softmax of the three models, history items masked (as Gate 2).
- Policy at budget b: the share b of half-B users with the highest detector value on the deployment's base model receive the ensemble list; all others receive the base model's list. Each deployment flags with its own base model.
- Detectors: primary = u_topk_instability (20 passes) of the base model; secondary = d_entropy (zero extra passes).
- Budgets: 10%, 20% (primary), 30%, 50%; plus 0% (single model) and 100% (full ensemble).
- Comparator: random flagging at the same budget, 1,000 draws (seed 42), independently per deployment.
- Outcome: per-user Dis@10 = 1 minus the mean Jaccard@10 over the 3 deployment pairs (X-Y, X-Z, Y-Z), on half B. Reduction R(policy) = mean Dis@10(0%) minus mean Dis@10(policy).
- Accuracy: NDCG@10 on the test item, averaged over the 3 deployments.
- Serving cost per user (forward passes): 1 + b x (M - 1), plus the detector (20 passes for the primary, 0 for d_entropy). Reported for every policy.

## 3. Criteria (on half B; counts over 20 pairs)

- G4-0 (ensembling stabilises at all): R(100%) > 0 with paired bootstrap 95% CI lower bound > 0 (1,000 resamples, seed 42), in >= 16 of 20. If G4-0 fails, G4-1 to G4-3 are not evaluated.
- G4-1 (targeting beats random): at b = 20%, R(targeted) >= 1.5 x the median R(random) and above its 97.5th percentile, in >= 14 of 20.
- G4-2 (efficiency): at b = 20%, R(targeted) / R(100%) >= 0.40, in >= 14 of 20.
- G4-3 (no accuracy cost): at b = 20%, NDCG@10(targeted) / NDCG@10(single) - 1 >= -0.01, in >= 14 of 20.
- Secondary (reported, not decisive): the same quantities for d_entropy, the budget curves, and the share of R(100%) captured at each budget.

## 4. Decision rule

- G4-0, G4-1, G4-2, G4-3 pass: the paper adds a tool claim: targeted ensembling captures at least 40% of the stabilisation at 20% of the extra serving cost, without accuracy loss.
- G4-1 passes, G4-2 fails: the paper states that the detector finds where ensembling helps most, but most of the benefit still needs broad ensembling.
- G4-1 fails: reported as a negative result; the paper stays analytical.
- A count within 1 of its threshold is reported as borderline; no reframing after seeing the data.

## 5. Stated in advance

- The primary detector costs 20 passes, more than the 2 extra passes of a full 3-model ensemble. The efficiency claim is therefore about where stability is gained, and holds as a serving-cost saving only with a cheap detector (d_entropy, or 5 passes when ensemble members are costly). The paper will say so.

## 6. Outputs (Drive folder pcr_rec_gate1b, prefix gate4_)

gate4_ens_*.npy (ensemble top-10 lists), gate4_pairs.tsv, gate4_budgets.tsv, gate4_verdict.json, gate4_fig_budgets.png. Drive only, no /content, no zip.
