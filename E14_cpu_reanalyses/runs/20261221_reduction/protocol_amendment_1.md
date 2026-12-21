# Amendment 1 (2026-12-21, after the first job 792 stopped in R6 with a KeyError, before any R6 count was produced)

The protocol listed `E2_E6/E5/runs/20261217_historical_other_models/raw/` as an E5 input. That folder holds the RQ3
historical contrasts, not the same-code display comparisons, and its records have no `factor` field. The same-code
comparisons of the three added judges (Qwen3-VL-8B, Gemma-3-12B, InternVL3.5-8B; manuscript Fig. 6, exploratory
extension) are in `E2_E6/E5/runs/20261216_main/raw_ext48gb/` (48 GB runs, the main-text runs; the 24 GB copies in
`raw_ext24gb/` are replication checks and are not used). R6 uses `20261216_main/raw/` (Qwen2.5-VL-7B, Gemma4-12B) and
`20261216_main/raw_ext48gb/`. Nothing else changes. R1-R5 outputs of job 792 are recomputed by the rerun; the
script is deterministic.
