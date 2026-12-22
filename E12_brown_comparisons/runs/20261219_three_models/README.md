# E12 extension: three more judges on the Brown et al. comparisons

This run repeats `../20261218_main` for Gemma4-12B, Gemma-3-12B and Qwen3-VL-8B, so that the external check uses the same five judges as the other analyses. The calls (800 pairs x orders XY and YX = 1,600 per model), images, prompt P0, decoding (BF16, greedy, seed 42, 24 new tokens), runner and parsers are those of the main run; the model is the only change. The design is set in `protocol.md`, frozen before the first call (hashes in `logs/frozen_before_run.sha256`). The protocol has no amendments.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen protocol; everything it does not name is as in `../20261218_main/protocol.md` |
| `calls/` | byte copy of the main run's calls file and `frozen.json` |
| `code/infer_job.sh`, `code/e12_throughput.py`, `code/e12_freeze.py` | model calls (all three models in one job on one 48 GB GPU slice), 40-call throughput pilot (`logs/throughput.json`), freeze (`raw/FROZEN.json`) |
| `code/e12_analyze.py`, `code/e12_independent_check.py` | the main run's analysis and independent check with the model list and raw folder changed (`code/diff_analysis_vs_20261218_main.txt`) |
| `code/e12_five_models.py` | joins the main run's two models and this run's three models into one table after checking both runs' `raw/FROZEN.json` |
| `code/diff_vs_20261218_main.txt` | diff of the call-side copies against the main run |
| `raw/` | model outputs and manifests, one pair of files per model |
| `analysis/` | per-call and summary tables, ranges over the participants and over the leave-one-method-out recomputations; `five_models_*.csv`; `validation.log`, `independent_check.log`, `five_models.log` |
| `logs/analysis_code_before_results.sha256` | hashes of the analysis code, written before the raw files were frozen |

The held-out choices are read from the main run's `private-cache/`, which is not shipped (see `../20261218_main/README.md`). For the same reason three result tables are not shipped: `analysis/pair_outcomes.csv`, `analysis/per_participant.csv` and `analysis/leave_one_method_out.csv`. Together with the shipped model choices, the last one is enough to compute the participants' individual choices. The analysis writes all three again; their ranges are in `per_participant_spread.csv` and `leave_one_method_out_range.csv`.

## Rerun

From the package root, after the main run's `private-cache/` and `blinded_inputs/` have been prepared (first two commands of `../20261218_main/README.md`):

```bash
R=E12_brown_comparisons/runs/20261219_three_models
python3 $R/code/e12_analyze.py && python3 $R/code/e12_independent_check.py && python3 $R/code/e12_five_models.py
```

On success the scripts print `E12_ANALYZE_OK`, `INDEPENDENT_CHECK_OK` and `E12_FIVE_OK`.

Model calls (GPU): `bash $R/code/infer_job.sh`, which ends with `E12_INFER_OK`. The calls need the main run's rendered images, which are not shipped. Move the shipped `raw/` aside first, because the runner skips calls that are already present.

## Notes

- Gemma4 runs with the library overlay used for Gemma4 in all experiments (transformers 5.16.1).
- As in the main run, no binomial interval or test is computed, and no result is called better or worse than chance.
