# E7b — full RQ2 rendering grid for Qwen3-VL-8B, Gemma-3-12B and InternVL3.5-8B (frozen 2026-12-17 before any call)
- Purpose: the same core model set in every RQ. With this run all five RQ1 models have the full
  grid (Qwen2.5-VL: archive; Gemma4: `../20261217_main`). Approved by the authors on 2026-12-17.
- Calls: exactly the 17 frozen per-condition files of `../20261217_main/calls/` (hashes in its `frozen.json`);
  the calls contain no model-specific content. 102,000 calls per model, same queue order.
- Models/revisions and runner as in E1/E2 (`E2_E6/common/run_calls.py`); BF16, greedy, batch 1, seed 42,
  max_new_tokens 24, unmodified P0, original image layout, no retry.
- Device: one 48 GB Slurm slice per model (`--vram 40`), all 17 conditions of a model in one job on one device.
  Gemma4 runs on 24 GB slices; all contrasts are within model. Gemma-3 and InternVL3.5 have 10 archived conditions
  from another software stack; they are re-run here so that each model's 17 conditions share one environment.
- Resumable: a finished condition leaves `raw_<model>/done__<file>`; the runner skips completed call ids.
- Analysis: identical to `../20261217_main/protocol.md` (same metrics, flip grouping, bootstrap, parsers).

## Addendum 1 (2026-12-17, before any call of this run) — one setup for all five models
The authors require that, within one experiment, nothing but the manipulated variable differs. Therefore the
full grid is run here for **all five primary models** (Qwen2.5-VL-7B and Gemma4-12B added) with one setup:
same 17 call files, same runner, one 48 GB Slurm slice per model (`--vram 40`), same decoding and parsing.
The five-model grid reported in the paper comes only from this run. Consequences:
- the archived Qwen2.5-VL grid (older runner, other GPU) and the Gemma4 run on the 24 GB container slice
  (`../20261217_main`) are not mixed into the tables; they are used only as replication checks
  (verdict agreement per condition);
- InternVL3-8B stays an archived, historical result.
Start order: Gemma4, Qwen2.5-VL, InternVL3.5, Gemma-3, Qwen3-VL (one job each, resumable).

## Addendum 2 (2026-12-18 15:20 UTC by file time; the heading first said 15:40 by mistake; analysis job 637 started 15:23 UTC; after Gemma4 and Qwen2.5-VL finished, before any metric of this run was computed)
Exact analysis, applied unchanged to every model once its 17 conditions are complete (script `code/e7b_analyze.py`,
independent recomputation `code/e7b_independent_check.py`; outputs in `analysis/`).
- Validation per model: each condition file has 6,000 rows whose call ids equal the frozen call file's ids (no
  duplicate, none missing); the manifest's calls hash equals `../20261217_main/calls/frozen.json`; one model revision
  and one GPU device name over all sessions; counts of strict and lenient parse failures and of verdicts that differ
  from the verdict-token argmax are logged.
- Definitions (same as the archived RQ2 analysis, `original_archive/code/05_analysis/rq2/analyze_gemma4_reduced.py`), per
  condition x language (1,000 pairs) and parser: accepted = both orders parsed and the same snippet chosen;
  S = 1 - accepted/1,000 (parse failures count as not accepted); conditional accuracy = correct accepted / accepted;
  E = correct accepted / 1,000; D = share of pairs where the sign of c = (m_AB - m_BA)/2 (effective verdict-token
  margins, Gemma4 soft cap applied once by the runner) matches the human preference, c = 0 or missing counted as 0.5;
  A/A and B/B pair counts; first-position rate. Gold = `human_preference` of `original_archive/data/pairs/rq2_pairs_3000_seed42.csv`.
- Parsers: strict primary; lenient (archive parser) alongside.
- Intervals: snippet-cluster bootstrap (`E2_E6/common/stats.py`: `pair_weights`, seed 20261216, 10,000 replicates,
  one weight matrix per language shared by all conditions of a model), 95 % percentile. Language summary =
  equal-weight mean of the three languages.
- Change against the baseline rendering (`monokai_dark__fs20__wrap80__lnon`): for each of the other 16 conditions,
  delta S, delta E, delta D (condition - baseline) with paired bootstrap intervals and bootstrap p; Holm over the 16
  conditions within model x parser x language-or-mean x metric. Not a test of any paper claim by itself.
- Flips: `../20261217_main/code/e7_flips.py` unchanged, lenient parser primary (= archive parser), strict as sensitivity.
- Replication checks (not mixed into the tables): Qwen2.5-VL vs the archived full grid (package
  `A_B_PAIR_LEVEL.csv`, 17 conditions): share of presentations with the same chosen snippet, and S/E/D differences;
  Gemma4 vs the 24 GB container run (`../20261217_main/raw`, 17 conditions) and vs the archived Gemma4 calls
  (10 conditions: reduced grid, blur 1/2, friendly): same comparisons. Archived values are recomputed from the
  archived pair or call files with the definitions above and the archive parser.
- Nothing is called a replication failure or success by threshold; agreement shares are reported as they are.

## Addendum 3 (2026-12-19 05:50 UTC, before any Qwen3-VL call had finished a condition) — Qwen3-VL device
The authors decided that GPU slice size is not a factor of this experiment and that the Qwen3-VL-8B grid of the
five-model table comes from the run on the two 24 GB container slices (`../20261219_qwen3_24gb/`), not from a 48 GB
Slurm slice; Slurm job 592 was cancelled before it started. Everything else is unchanged (same 17 frozen call files,
runner, environment, decoding, parsing and analysis). The methods state the device per model. For scale, the same
Gemma4-12B calls on a 24 GB and a 48 GB slice gave the same verdict in 96.3–97.0% of presentations per condition
(Addendum 2 replication check). `code/e7b_analyze.py`, `code/e7b_independent_check.py` and `code/analyze_job.sh`
read Qwen3-VL from that folder.

## Addendum 4 (2026-12-19 07:11 UTC; after the Qwen2.5-VL and Gemma4 metrics of Addendum 2 had been computed and re-scored, before any Gemma-3, InternVL3.5 or Qwen3-VL metric was computed) — corrected Dorn-Java labels
The 90 Dorn-Java human ratings of the 552-snippet table were shifted by one column of `DatasetDorn.zip`. Gold is now
`human_preference` of `<REPRO_ROOT>/labels_dorn_corrected/rq2_pairs_3000_seed42.csv`: Java pairs
whose corrected |dz| is below 0.2 are removed (62 of 1,000) from every output, including the label-free S and flips
and the replication checks, so all metrics describe the same 2,938 pairs; kept Java pairs use the corrected
preference; Python and CUDA are unchanged. Everything else (calls, runner, parsers, metrics, Holm families,
bootstrap) is unchanged. Primary results: `analysis_dornfix/` and `report_dornfix/` from `code/dornfix/`
(`DIFF.txt`); `analysis/` (original labels) is kept as the identity reference (`analysis_dornfix_original/` must
reproduce it). This was decided after the two-model results were known with both label sets
(`analysis_dornfix/DORNFIX_NOTE.md`); the rule is the stage-1 rule and does not depend on those results.
Five-model order: `code/analyze_job.sh` (original labels), then `code/dornfix/analyze_job_dornfix.sh original` and
identity test, then `code/dornfix/analyze_job_dornfix.sh corrected`, each with all five models.
