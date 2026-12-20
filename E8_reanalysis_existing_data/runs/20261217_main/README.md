# E8: re-analysis of the RQ1 data at matched coverage

This run makes no model call. It re-analyses the stored RQ1 outputs of the five primary judges (Gemma4-12B, Qwen2.5-VL-7B, InternVL3.5-8B, Gemma-3-12B, Qwen3-VL-8B) on the 9,000 RQ1 pairs (3,000 each for Java, Python and CUDA) against three snippet-scoring baselines (MLP, SVR, voting). Part A compares judges and baselines at matched coverage, keeping the most confident pairs (judge: |c|; baseline: score difference); part B separates the choice of the best baseline from its evaluation with 2,000 random half-splits of source groups. Intervals use a snippet-cluster bootstrap (seed 20261216, 10,000 replicates), with Holm correction over the 15 primary tests. The plan and inputs are frozen in `protocol.md`; there is no amendment.

Inputs (read only): `original_archive/results/rq1_viability/pair_level/`, `original_archive/data/pairs/rq1_pairs_9000_seed42.csv` and `original_archive/data/features_and_baseline_predictions/java/ml_replication/canonical_pairwise_predictions.csv`.

`analysis_dornfix/` holds the analysis with the corrected human labels (`labels_dorn_corrected/`), which is the analysis reported in the paper. `analysis_dornfix_original/` repeats it with the original labels, and its job checks that every value equals `analysis/`.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen analysis plan |
| `code/analyze_job.sh`, `code/e8_analyze.py` | parts A and B with the original labels |
| `code/e8_independent_check.py` | recomputes the primary contrasts with the csv module only |
| `code/dornfix/` | copies of the scripts that read the labels from a given folder; `dornfix_job.sh` runs both label sets; `DIFF.txt` lists each change against the original script |
| `analysis/`, `analysis_dornfix/`, `analysis_dornfix_original/` | `accuracy_coverage_curves.csv` (coverage 5-100%), `matched_coverage_levels.csv` (levels (a)-(e) of `protocol.md`), `matched_coverage_contrasts.csv` (differences, intervals, bootstrap p, Holm), `baseline_split_selection.csv` and `baseline_optimism.csv` (part B), `validation.log` (printed tables) |
| `analysis_dornfix*/dornfix_rescore.json` | label folder, Java baseline source, counts of re-scored flags |
| `analysis_dornfix_original/identity_test.txt` | cell-by-cell comparison with `analysis/` |
| `report/`, `report_dornfix/`, `report_dornfix_original/` | `independent_check.log` for each analysis |

## Rerun

From the package root, in that order (CPU only; Python packages in `requirements-analysis.txt`, interpreter set with `PYTHON`):

```
bash E8_reanalysis_existing_data/runs/20261217_main/code/analyze_job.sh            # prints E8_ANALYSIS_OK
python3 E8_reanalysis_existing_data/runs/20261217_main/code/e8_independent_check.py
bash E8_reanalysis_existing_data/runs/20261217_main/code/dornfix/dornfix_job.sh    # prints IDENTITY_OK, then DORNFIX_JOB_OK
```

There is no GPU step: E8 needs neither the models nor the rendered images.

## Notes

- With the corrected labels, Java has 2,809 pairs and the Java baselines come from the refit on those labels (`results/dorn_java_realign/tables/baselines_java_pair_level_corrected.csv`), not from the prediction file named in `protocol.md`.
- The reference best baseline per language is that of the original analysis: MLP for Java, voting for Python, SVR for CUDA.
