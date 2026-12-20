# E10 protocol amendment 1: corrected Dorn-Java labels (written 2026-12-19, before any E10 judge call)

`protocol.md` is unchanged. This amendment was written and hashed (`logs/amendment1_before_results.sha256`) while no
E10 judge call had run (no file in `raw/` or `pilot/`); the 24 GB slices were still running the Qwen3-VL grid.

Reason: the 90 Dorn-Java human ratings of the 552-snippet table were shifted by one column of `DatasetDorn.zip`
(each snippet carried the previous snippet's rating). Corrected labels:
`<REPRO_ROOT>/labels_dorn_corrected/` (README, build script, checksums).

Changes to "Outcomes and analysis":
1. Gold is `human_preference` of `labels_dorn_corrected/rq2_pairs_3000_seed42.csv`. Java pairs whose corrected
   |dz| is below 0.2 are removed (62 of 1,000); kept Java pairs use the corrected preference. Python and CUDA pairs
   are unchanged. The analysed set is 2,938 pairs (Java 938, Python 1,000, CUDA 1,000).
2. The removed pairs leave every output, including the label-free ones (S, AA/BB, first-position rate, flips
   between screens) and the replication against E7, so that all metrics describe the same pairs (as in the re-scoring of
   the archived Java results and the E7b re-scoring). Raw-call checks still cover all 18,000 calls per model.
3. Everything else is as frozen: screens, judges, calls, parsers, metrics, contrasts, Holm families, bootstrap
   (B 10,000, seed 20261216, clusters from the unchanged snippet code), reading rules.
4. Primary results: `analysis_dornfix/` (copies in `code/dornfix/`, label path from `LABEL_DIR`; `DIFF.txt`).
   `analysis/` (the frozen script on the original labels, submitted by `code/after_run.sh`) is kept as the
   identity reference: the copy run on the original labels (`analysis_dornfix_original/`) must reproduce it
   (`code/dornfix/compare_identity.py`, IDENTITY_OK) before the corrected results are used.
5. Order: `code/dornfix/after_analyze.sh` waits for E10_ANALYZE_JOB_OK, then submits one CPU job
   (`code/dornfix/dornfix_all_job.sh`): original-label run, identity test, corrected run, independent check.
   Success marker E10_DORNFIX_ALL_OK.
