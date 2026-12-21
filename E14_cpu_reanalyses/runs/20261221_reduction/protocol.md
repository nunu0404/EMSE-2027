# E14 follow-up: five-judge replacements for archived four-judge numbers and diagnostics of unusable answers

Written 2026-12-21, before the scripts in `code/` were written or run. Post hoc and exploratory, like E14
(`../20261220_main/protocol.md`). No model calls. Inputs are existing outputs only:

- Five-judge display grid (E7): raw calls of `E7_rq2_fullgrid_gemma4/runs/20261217_other_models/raw_{qwen,gemma4,internvl3_5,gemma}/`
  and `E7_rq2_fullgrid_gemma4/runs/20261219_qwen3_24gb/raw/`; corrected labels
  `labels_dorn_corrected/rq2_pairs_3000_seed42.csv` (2,938 analysed pairs); existing grid analysis
  `E7_rq2_fullgrid_gemma4/runs/20261217_other_models/analysis_dornfix/` (read only).
- Same-code displays (E5): `E2_E6/E5/runs/20261216_main/raw/` and `E2_E6/E5/runs/20261217_historical_other_models/raw/`.
- API judges (E13): `E13_frontier_api/runs/20261219_api3/raw/{opus55,haiku55,sol62}.jsonl`.

Purpose: the manuscript cites the earlier four-judge display runs (blur table, jointly accepted reversals, four-display
matched subset, two-width referral policy, one reversal example). The same quantities are computed here on the
five-judge grid so that every display table of the main text uses one run, one runner and the five open judges.
Separately, the unusable answers that the manuscript reports without explanation are classified.

## Analyses

R1 Blur table. For each judge, E (accepted and correct / all pairs) at the default display (monokai, 20 px, 80
columns) and at Gaussian sigma 1, 2, 4, and the sigma-4 minus default difference with its interval and Holm p, copied
from `analysis_dornfix/condition_metrics.csv` and `delta_vs_baseline.csv` (strict parser = grid primary; lenient also
listed). Language means with equal weights. No new bootstrap.

R2 Jointly accepted reversals (replaces the archived Table 22). For each judge and each single-setting change
(Friendly 20/80, mono 20/80, monokai 24/80, monokai 20/60, no indentation, no blank lines, sigma 4) against the
default: among pairs accepted (both orders usable and same snippet) at both displays, count pairs whose accepted
snippet differs. Pooled over languages, as in the archived table. Lenient parser primary (the archived table used the
archive rule); strict listed.

R3 Four-display matched subset. Pairs accepted at the default, 24 px, 60 columns and sigma 4 (all monokai); per
judge, reversals of each of the three changes against the default within that subset. Lenient primary, strict listed.

R4 Two-width referral policy (replaces the archived Gemma4 numbers of Discussion 5.2). Per judge: referrals at 80
columns (not accepted); referrals when a pair is decided automatically only if accepted at both 80 and 60 columns
with the same snippet; automatic disagreements with the corrected labels under each rule; all also per 1,000 pairs
(pooled counts over 2,938 pairs). Lenient primary, strict listed.

R5 Reversal example. Whether Java pair u3_0775 (manuscript Fig. 5) is accepted at both widths with different snippets
for Gemma4 in the grid (both parsers). If not, list the Gemma4 grid reversals between 80 and 60 columns among Java
pairs where exactly one snippet gains displayed rows at 60 columns, for the authors to choose from.

R6 Unusable answers.
- E5: for each judge and factor, calls without a strict verdict; how many of them state that the two images or
  snippets are identical or the same (case-insensitive regex `identical|same`); programs with at least one such call.
- E13: Opus refusals by stop_reason, stop_details category, language, condition, route and number of pairs and
  snippets; Haiku and Sol responses without a strict verdict, classified as (a) text followed by a final verdict line,
  (b) verdict elsewhere, (c) no verdict; lenient parse failures.

All counts are descriptive. No hypotheses, no direction expected. Outputs: `analysis/<R*>/`, log `logs/`.
An independent recount of R2 and R4 with separate code (`code/check.py`) must agree exactly.
