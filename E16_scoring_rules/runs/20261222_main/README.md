# E16: how tied and missing scores are counted, and a second count of the main results

No model call. The run reads the raw judge outputs and result files of E1, E3, E7 and E10 and the corrected labels (`labels_dorn_corrected/`). All results here are post hoc sensitivity analyses, except rule A for E10, which is that run's own rule.

## Part 1: four rules for tied and missing scores

The score average c = (m_AB - m_BA)/2 names no snippet when it is exactly zero (a tie) or when a margin is missing in at least one order. The experiments treat such pairs in two ways: E1, E2, E3, E8 and E15 count them as errors, and the D columns of E7 and E10 give them half credit. This part computes the affected quantities under every rule.

| Rule | Tie | Missing | Denominator |
|---|---|---|---|
| A | 0.5 | 0.5 | all pairs |
| B | 0 | 0 | all pairs |
| C | 0.5 | 0 | all pairs |
| D | left out | left out | pairs with a nonzero score |

Under rule D the compared conditions can hold different pairs.

## Part 2: second count

`code/recount.py` parses the verdicts again from the raw outputs and recounts four results: changes of the decision from text to image (E1), from 80 to 60 columns, by row gain, and by theme and width (E7). It shares no code with the earlier analyses. `code/compare_recount.py` compares it with E14 A01, E15 C1 and E15 C4. The Holm families of the row-gain and theme/width comparisons were chosen for this run, after the results were known.

## Files

| Path | Content |
|---|---|
| `protocol_tie_rules.md`, `protocol_recount.md` | rules and definitions, written before the scripts for E10 and for the second count were run; the E1 and E3 analysis applies the same four rules |
| `code/tie_rules_e10.py`, `code/check_tie_rules_e10.py` | E10 under the four rules; independent check with its own reader and bootstrap |
| `code/tie_rules_e1_e3.py`, `code/check_tie_rules_e1_e3.py` | E1 and E3 under the four rules; check against the raw calls, E14 A13 and the E3 summaries |
| `code/recount.py`, `code/compare_recount.py` | second count and its comparison |
| `code/run_all.sh` | runs all of the above |
| `analysis/e10_*.csv` | accuracy, tests, counts of ties and missing scores, and their share of the rule A accuracy |
| `analysis/e1_e3_scoring_sensitivity.csv` | E1 and E3: accuracy and differences per rule, with 95% intervals |
| `analysis/recount.csv`, `analysis/recount_comparison.csv` | second count; the same rows with the earlier value, where one exists |
| `logs/` | output of each script |

Intervals: snippet-group bootstrap within language, 10,000 draws; seed 20261216 for E10 (as in that run), 20261222 elsewhere.

## Rerun

From the package root (CPU, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E16_scoring_rules/runs/20261222_main/code/run_all.sh     # E16_RUN_ALL_OK
```
