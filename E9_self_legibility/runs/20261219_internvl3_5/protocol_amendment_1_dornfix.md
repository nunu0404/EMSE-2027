# E9 InternVL3.5 extension, protocol amendment 1: corrected Dorn-Java labels (written 2026-12-19, before the GPU job started)

`protocol.md` is unchanged. Written and hashed (`logs/amendment1_before_results.sha256`) while Slurm job 654 was
still pending: no transcript of this run existed (`raw/` and `pilot/` empty).

Reason: the 90 Dorn-Java human ratings of the 552-snippet table were shifted by one column of `DatasetDorn.zip`.
Corrected labels: `<REPRO_ROOT>/labels_dorn_corrected/`.

1. Transcript-level outcomes (token F1 and everything not using human labels) are unchanged by this amendment.
2. Pair-level verdict states (correct / wrong / deferred) use `human_preference` of
   `labels_dorn_corrected/rq2_pairs_3000_seed42.csv`; Java pairs whose corrected |dz| is below 0.2 are removed (62 of
   1,000), as in the E9 main re-scoring (`../20261218_main/analysis_dornfix/DORNFIX_NOTE.md`).
3. The archived-totals check compares with the E7 five-model analysis scored with the same labels
   (`E7_rq2_fullgrid_gemma4/runs/20261217_other_models/analysis_dornfix/condition_metrics.csv`).
4. Primary results: `analysis_dornfix/` (copies in `code/dornfix/`, `DIFF.txt`); `analysis/` from the frozen scripts
   is kept as the identity reference. Order and markers: `code/dornfix/dornfix_job.sh` (E9X_DORNFIX_JOB_OK), run after
   `code/analyze_job.sh` and after the E7 five-model corrected analysis.
5. Everything else is as frozen (calls, decoding, token rule, bootstrap, tables).
