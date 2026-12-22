# RQ3a: forest trained on source features, compared with the image judges at equal coverage

CPU only, about two minutes. No judge is run: the image judges enter through the archived pair scores of RQ1.

## Setting
| Item | Setting |
|---|---|
| Snippets, pairs | 552 snippets and the 8,809 retained pairs of `labels_dorn_corrected/` (Java 2,809, Python 3,000, CUDA 3,000) |
| Features | the 27 archived source features, columns in file order, no imputation (no value is missing) |
| Target | `human_score_z_within_dataset` (corrected ratings) |
| Source groups | identical source after collapsing whitespace, within a language |
| Folds | groups sorted by normalized source, shuffled with `numpy.random.default_rng(42).permutation` (a new generator for each language), fold = position modulo 5 |
| Models | one per language and unordered combination of the two test folds (15 per language, 45 in total); both test folds are left out, also when the two snippets share a fold |
| Training rows | sorted by snippet identifier |
| Forest | `RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)`, other arguments at their defaults |
| Versions | Python 3.13.11, numpy 2.5.0, scikit-learn 1.9.0, pandas 3.0.1, scipy 1.18.0 |
| Decision | the snippet with the higher predicted score; equal scores are errors (none occurred) |

**Coverage.** Each system ranks its own pairs within a language by absolute score difference (forest) or absolute averaged margin
(judges). Ties are broken by pair identifier; missing margins rank last, after finite zeros. The pair at the cutoff enters with
fractional weight. Language results are averaged with equal weight.

**Intervals.** 2,000 bootstrap replicates (seed 20261216, a new generator for each language) draw the source groups with
replacement; a pair weighs the product of the counts of its two groups. Every system is ranked again within each replicate.
Intervals are the 2.5th and 97.5th percentiles, pointwise, and condition on the fitted predictions and folds. The table without
the 1,843 cross-dataset Java pairs uses 10,000 replicates (seed 20261220).

## Files
| File in `analysis/` | Content |
|---|---|
| `folds.csv` | source group, position after the shuffle and fold of each snippet |
| `pair_predictions.csv` | folds, training size, both predicted scores, choice and correctness for each pair |
| `environment.json` | versions and the ordered feature list |
| `accuracy_at_coverage.csv` | accuracy of the forest and the five judges at 25, 50, 75 and 100% coverage, by language and mean |
| `judge_minus_forest.csv` | paired differences at the same coverages |
| `accuracy_at_judge_decisions.csv` | accuracy when each system decides as many pairs per language as the judge accepted |
| `within_dataset_half_coverage.csv` | differences at 50% coverage without the cross-dataset Java pairs |
| `sensitivity/` | the same tables for other settings (below) |

## Commands
```
bash run_all.sh                    # everything; NP=<processes>, SKLEARN_180=<folder> for part S4
python3 -B code/forest.py          # folds, fits, pair predictions
python3 -B code/analyze.py         # tables
python3 -B code/check.py           # second computation that does not import the first
python3 -B code/sensitivity.py S1  # S1 to S6
```
S4 needs scikit-learn 1.8.0: `pip install --no-deps --target <folder> scikit-learn==1.8.0`, then `SKLEARN_180=<folder> bash run_all.sh`.
Without that variable S4 is skipped and its stored tables stay as they are.

## Sensitivity
S1 fold seeds 43–47. S2 forest seeds 43–47. S3 training rows in the order of the feature files. S4 scikit-learn 1.8.0.
S5 exact decimal conversion of the input numbers. S6 other bootstrap draws for the same forest.
These values stand next to the main values and do not replace them.

S5 exists because the default number parser of pandas returns 28 of the 552 target values with a different last binary digit
(at most 2.2e-16). This can decide a tied split. With exact conversion 9 of the 8,809 choices change, all in Java. The
main run uses the default parser.

| Forest accuracy (%), mean of the languages | 25% | 50% | 75% | 100% |
|---|---|---|---|---|
| Main | 84.65 | 78.80 | 74.01 | 69.06 |
| S1, range over five fold seeds | 83.97–85.48 | 78.58–79.87 | 74.14–75.00 | 68.80–70.38 |
| S2, range over five forest seeds | 83.89–84.53 | 78.61–78.90 | 73.74–74.07 | 68.86–69.18 |
| S3 | 84.25 | 79.15 | 74.17 | 69.25 |
| S4 | 84.61 | 78.79 | 74.01 | 68.95 |
| S5 | 84.65 | 78.75 | 74.04 | 69.05 |

The intervals for Qwen3-VL-8B and Gemma-3-12B minus the forest are below zero at all four coverages in every variant. The
interval for InternVL3.5-8B at 100% coverage is [−8.57, −0.09] in the main run. Its upper end lies between −0.06 and 0.24 with other
bootstrap draws (S6), while four of the five other fold seeds (S1) put the whole interval below zero; the comparison is left open.
