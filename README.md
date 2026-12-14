# Seed-induced recommendation arbitrariness: transferable hybrid detector

Code, pre-registrations and result files for the paper
"A Transferable Hybrid Detector of Seed-Induced Recommendation Arbitrariness in Sequential Recommenders" (IJIES, under review, paper ID 20268152).

Retraining a sequential recommender with a different random seed changes most of a typical user's top-10 list. The paper measures this per user (Dis@10), finds which sources of training randomness cause it, tests whether flagged users can be stabilised cheaply, and proposes a detector (LightGBM on eight single-pass signals plus Monte Carlo dropout instability) that predicts it from one trained model and transfers to new datasets of the same backbone without labels.

## Repository layout

| Folder | Content |
|---|---|
| `code/train_gate1b_seeds_42_1to4.ipynb` | Trains SASRec, GRU4Rec and DAE (MeanPool) with seeds 42 and 1 to 4 on the five datasets and writes the ranking files. Only Part 1 (seed robustness) of this notebook is used by the paper. |
| `code/train_gate3_models.ipynb` | Trains seeds 5 to 9 (SASRec, GRU4Rec, DAE) and 42, 1 to 9 (BERT4Rec), and the source-decomposition models (cell W6). Its first seven code cells define data loading, models, training and the ranking pass used by every later step. |
| `code/cells/` | One Colab cell per experiment (see the table below). Each cell reads and writes only the Drive folder `pcr_rec_gate1b`. |
| `code/export_per_user_scores.py` | Exports the per-user files in `results/per_user/`. |
| `code/reproduce_transfer_and_flags.py` | Regenerates H_T, the top-20% flags, precision at 20% and the paired bootstrap comparisons of Section 5.5 from `results/per_user/` alone (CPU, no checkpoints); writes `results/rev2_transfer_reproduced.tsv` and, with `--write-scores`, the `H_T` column. |
| `preregistration/` | The pre-registration of every experiment, as written before it was run. The line "Status: DRAFT, awaiting approval" records the moment of writing; each document was approved and frozen before any of its quantities was computed. Dates are those written in the documents; they were not deposited in a third-party registry. |
| `results/` | Per-pair result files and verdicts of every experiment (TSV/JSON). |
| `results/per_user/` | One compressed TSV per dataset and backbone for the setting of Section 5.5 (reference seed 5, outcome seeds 42 and 1 to 4): the nine detector inputs (S1 to S8 and MC5), the label `dis10_label` (Dis@10), `P2`, the in-domain hybrid score `H_in_domain` and the transferred score `H_T` (both given for half B only) and the `half_B` flag. Rows follow the sorted user ids. Values are rounded to six significant digits; Spearman correlations recomputed from these files reproduce the reported values to the fourth decimal. |
| `results/per_user_overlaps/` | One compressed TSV per dataset and backbone, sixth dataset included, rows aligned with `results/per_user/`: for every user the number of top-10 items shared by each of the 10 pairs of outcome models (seeds 42 and 1 to 4) and by the reference (seed 5) and P2 (seed 6) models. Dis@10 = 1 − mean over the 10 pairs of c/(20 − c), and P2 = 1 − c/(20 − c) for the reference-P2 pair; both reproduce the archived values exactly. |
| `manifests/` | Seeds of every experiment (`seeds.tsv`) and the fixed splits and settings (`splits_and_settings.md`). |

In code and result files the backbone called MeanPool in the paper is labelled `DAE`.

## Experiments, code and results

| Paper section | Pre-registration | Code | Main results |
|---|---|---|---|
| 5.1 Characterisation | `01_characterisation.md` | `g1_characterisation.py`, `x_supplementary_characterisation.py` | `alt1_pairs.tsv`, `alt1_verdict.json`, `alt1x_*.tsv` |
| 3.2 Number of MC passes (exploratory) | none | `x_number_of_mc_passes.py` | `alt1x_mcpasses.tsv` |
| 5.1, 5.3 Score geometry and MC-mean stabiliser | `02_geometry_and_stabilisation.md` | `g2_geometry_and_mc_stabiliser.py` | `alt1g2_test*.tsv`, `alt1g2_verdict.json` |
| 5.1, 5.2 Replication and sources of randomness | `03_replication_and_sources.md` | `g3_replication_and_sources.py`, `g3x_shared_layer_ulp.py` | `gate3_W1..W6.tsv`, `gate3_x_bitl.tsv`, `gate3_verdict.json` |
| 5.3 Targeted ensembling | `04_targeted_ensembling.md` | `g4_targeted_ensembling.py`, `g4x_deciles.py` | `gate4_*.tsv`, `gate4x_*.tsv`, `gate4_verdict.json` |
| 5.4 Baselines | `05_baselines.md` | `g5_baselines.py` | `gate5_*.tsv`, `gate5_verdict.json` |
| 5.5 Hybrid detector and transfer | `06_hybrid_detector.md` | `g6_hybrid_detector.py` | `gate6_part1.tsv`, `gate6_part2.tsv`, `gate6_verdict.json` |
| 5.1, 5.6 Robustness (rank populations, four reference models, flag agreement, precision at 20%, cost-matched models, accuracy equivalence, intersections, leave-one-out) | `07_robustness_and_untouched_dataset.md` | `r_robustness_saved_files.py` | `rev_summary.json`, `rev_partitions.tsv`, `rev_accuracy_equivalence.tsv`, `rev_intersections.tsv`, `rev_single_reference_deciles.tsv`, `rev_pooled_leave_one_out.tsv` |
| 5.6 Untouched sixth dataset (Amazon Beauty 2014) | `07_robustness_and_untouched_dataset.md` | `r_untouched_dataset_beauty.py` | `rev_beauty.tsv`, `rev_beauty_verdict.json` |
| 3.4 Training cost | none | read from training logs | `rev_meta_all.tsv` |
| 3.2, 3.4, 5.6 Second revision: ties, spread and eligible items; elapsed time; outcome-seed sensitivity; audit exports | `08_outcome_seed_sensitivity.md` | `r2_audit_and_outcome_seeds.py` (CPU), `r2_elapsed_time.py` (T4 GPU) | `rev2_verdict.json`, `rev2_boundary_checks.tsv`, `rev2_seedsens_by_subset.tsv`, `rev2_seedsens_disjoint.tsv`, `rev2_timing.tsv`, `per_user_overlaps/` |

## How to reproduce

1. Open `code/train_gate1b_seeds_42_1to4.ipynb` and `code/train_gate3_models.ipynb` in Google Colab with a T4 GPU and a Google Drive folder `MyDrive/pcr_rec_gate1b`. The notebooks download ML-1M from GroupLens and the Amazon Reviews 2023 benchmark splits from the Hugging Face repository `McAuley-Lab/Amazon-Reviews-2023`. Run all cells; training is resumable.
2. Run the cells in `code/cells/` in the order of the table above. Each cell states at its top which notebook cells must be run first and whether a GPU is needed.
3. For the sixth dataset, run `r_untouched_dataset_beauty.py` after the first seven code cells of `train_gate3_models.ipynb`; it downloads `reviews_Beauty_5.json.gz` from the McAuley Amazon data page.

Every quantity in the paper is computed on half B of the users (`np.random.default_rng(42).random(n) >= 0.5`), with 1,000 bootstrap resamples seeded with 42. Model weights are not included because of their size; every model is regenerated from the seeds in `manifests/seeds.tsv`. On a different GPU or library version, retrained models may differ slightly from ours.

## Data

- MovieLens 1M: F. M. Harper and J. A. Konstan, ACM TiiS 5(4), 2015.
- Amazon Reviews 2023: Y. Hou et al., arXiv:2403.03952, 2024.
- Amazon Beauty 2014: J. McAuley et al., SIGIR 2015.

Please respect the licences of the original datasets.

## Licence

Code is released under the MIT licence (see `LICENSE`). Result files are released under CC BY 4.0.
