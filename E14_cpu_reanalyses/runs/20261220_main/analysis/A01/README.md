# A01 RQ4 from the five-judge grid (exploratory / post hoc reanalysis)

Source: E7 `20261217_other_models` (same runner, 17 rendering conditions x 6,000 calls per judge; Qwen3-VL-8B raw in
`20261219_qwen3_24gb/raw`), corrected human labels (`labels_dorn_corrected/`), 2,938 analysed pairs (Java 938,
Python 1,000, CUDA 1,000). No model call.

## Code and run
- `code/a01_common.py`: imports the source loaders and parsers unchanged (`code/dornfix/e7b_analyze.py`,
  `code/dornfix/e7_flips.py`, with `LABEL_DIR=labels_dorn_corrected`); one copied function (archived reduced-grid
  loader generalised from `archive_gemma4`), diff in `code/a01_common_diff.txt`.
- `code/a01_rq4_grid.py`, run by `code/a01_a03_job.sh a01` (Slurm, job 736, marker `E14_A01_OK`).
- Independent check: `code/check_a01_a03.py` (plain json/csv loops over the raw files, no shared code), job 745,
  `independent_check.log`, marker `E14_CHECK_A01_A03_OK` (1,600 transition rows, 0 mismatches).

## Parsers (one per table)
- S / E (yield) / D tables and the transitions: **strict** is primary (the source's S/E/D parser); lenient files
  are written alongside (`*_lenient.csv`).
- Flip tables: **lenient** primary (the source's flip parser); strict alongside.
- Archived series: the archived `parsed_choice` (treated as lenient in the source code).

## Files
| File | Content |
|---|---|
| `transitions_{strict,lenient}.csv` | 3x3 correct/incorrect/deferred transitions per judge, for the 16 contrasts against the baseline (monokai dark, 20 px, wrap 80; `family=anchored`) and the 24 one-factor contrasts inside the 12-cell grid (`family=grid_one_factor`: theme 12, type size 6, wrap width 6), per language and pooled (`language=all`); `changed` = pairs whose outcome differs, `net_*` = count under the second condition minus count under the first |
| `rq4_condition_metrics_{strict,lenient}.csv` | S, cond_acc, E, D per judge x condition x language (copied from `analysis_dornfix/condition_metrics.csv`, one parser per file) |
| `rq4_delta_vs_baseline_{strict,lenient}.csv` | change against the baseline with 95% snippet-cluster bootstrap interval and Holm p (copied) |
| `rq4_holm_significant_strict.csv` | rows of the strict delta table with Holm p < 0.05 |
| `rq4_flips_by_group_*.csv`, `rq4_flips_vs_theme_*.csv` | copied flip tables (lenient primary) |
| `wrap60_headline.csv` | wrap-60 contrast per judge: changed outcomes and net correct (both parsers), S/E/D change (strict) |
| `archive_agreement.csv` | archived four-judge series vs the new grid: same chosen snippet per presentation (source `compare()`, lenient), per condition x language |
| `archive_transitions_lenient.csv` | anchored transitions recomputed in the archived series (same 2,938 pairs and labels) |

## Choices where the protocol is not specific
- "Every grid contrast" = the 16 contrasts against the baseline plus the 24 one-factor contrasts of the source flip
  groups (all cells). Mixed-factor grid contrasts other than those against the baseline are not tabulated.
- Outcome per pair: correct = accepted (same snippet in both orders) and equal to the human preference; incorrect =
  accepted and different; deferred = not accepted, including parse failures. These are the source's `correct` and
  `accepted` indicators, so the counts equal `analysis_dornfix/condition_metrics.csv` (checked: 0 mismatches over
  5 judges x 2 parsers x 51 rows).
- Transitions are descriptive counts; inference on the net change uses the existing ΔE / ΔS intervals and Holm p.
- Tables 10-13, Fig. 3, App. F.3 and the RQ4a/b text are not in this folder; the CSVs above supply their numbers.
- Archived four-judge series = Qwen2.5-VL-7B (archived full grid, 17 conditions) and Gemma-3-12B, InternVL3.5-8B,
  Gemma4-12B (archived reduced grid + blur 1/2 + Friendly extensions, 10 conditions). Agreement for Gemma-3 and
  InternVL3.5 is new here (the source replication check covered Qwen2.5 and Gemma4 only; those rows are identical
  to `analysis_dornfix/replication_checks.csv`).

## Results (pooled 2,938 pairs)
Wrap 60 (monokai/20 px/60 columns vs baseline):

| Judge | changed lenient / strict | net correct lenient / strict | net deferred (strict) | ΔS strict [95% CI], Holm p | ΔE strict [95% CI], Holm p | ΔD |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 659 / 659 | +44 / +44 | -50 | -1.7 [-5.3, 1.8], 1.0 | +1.5 [-1.5, 4.6], 1.0 | +0.5, 1.0 |
| Gemma4-12B | 885 / 914 | +21 / +10 | +2 | +0.1 [-3.1, 3.3], 1.0 | +0.4 [-2.8, 3.5], 1.0 | +1.0, 1.0 |
| InternVL3.5-8B | 949 / 949 | -193 / -193 | +281 | +9.6 [5.3, 13.7], 0.003 | -6.5 [-10.1, -2.9], 0.006 | -0.2, 1.0 |
| Gemma-3-12B | 1,020 / 1,020 | -10 / -10 | +82 | +2.8 [-1.0, 6.5], 1.0 | -0.3 [-3.9, 3.2], 1.0 | +1.7, 1.0 |
| Qwen3-VL-8B | 988 / 988 | -65 / -65 | +129 | +4.4 [0.6, 8.2], 0.25 | -2.2 [-5.6, 1.2], 1.0 | +0.6, 1.0 |

ΔS/ΔE/ΔD in pp, equal-weight language mean. The archived Gemma4 series gives 865 changed / +6 correct for the same
contrast (lenient, same pairs and labels); the new grid gives 885 / +21 (lenient) and 914 / +10 (strict).

Holm-significant changes against the baseline (strict, equal-weight language mean, 16 conditions per metric):
Gemma4-12B none; Gemma-3-12B S at blur σ=4 (+11.3); Qwen3-VL-8B S at Friendly/20/60 (+6.6) and σ=4 (+9.7);
Qwen2.5-VL-7B S at the three 24 px/80-column cells (-10.3, -6.4, -5.8), E at monokai and Friendly 24/80 (+6.9, +4.0),
S/E at σ=4 (+9.7 / -8.7); InternVL3.5-8B S at all six 60-column cells (+8.7 to +11.3), no blank lines (+5.1) and
σ=4 (+24.6), E at five of the six 60-column cells (-5.1 to -6.5; Friendly/20/60 not significant), no blank lines
(-4.2) and σ=4 (-21.7), D at σ=4 only (-10.0). Across the 16 conditions, InternVL3.5 net correct is -135 to -193 at
every 60-column cell and -638 at σ=4.

Archived four-judge series, same chosen snippet per presentation (lenient, per condition, pooled over languages):
Qwen2.5 96.2-97.1% (17 conditions), Gemma4 94.9-96.3%, InternVL3.5 95.2-97.9%, Gemma-3 91.4-93.2% (10 conditions
each). The protocol's 94.9-97.1% holds for Qwen2.5 and Gemma4; Gemma-3 is below it and InternVL3.5 above it.
