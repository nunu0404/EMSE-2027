# E17: display reversals under other decision rules

No model call; post hoc and exploratory. The main analyses accept a verdict only if both orders of a pair name the same snippet. This run asks what remains of the display effects under other rules: a cut on the score difference, and an averaged score that decides every pair. Inputs: raw outputs of the five-judge grid (E7), the text and image runs of E1, the margin tables of E14 (A03) and the corrected labels. 2,938 pairs, baseline display 80 columns, Monokai theme, 20 px.

| Part | Question | Result |
|---|---|---|
| R1 | How do reversals from 80 to 60 columns depend on the score difference \|c\| at 80 columns? | Keeping the pairs at or above the median \|c\| removes 67.9–91.3% of the reversals and drops 16.8–37.5% of the pairs accepted at both widths (single-line parser) |
| R2 | Does the choice of the averaged score, which decides every pair, change with the display? | At 60 columns 10.6–21.4% of the choices change, 3.8–12.5 points more than for either theme change; all ten intervals exclude zero |
| R3 | Is agreement with the human preference better if a verdict must be the same at 80 and 60 columns than with a \|c\| cut of equal volume? | Not detected: the interval of the difference includes zero for all five judges |
| R4 | Are pairs with a small human rating difference deferred more often? | The point estimates say so for all five judges; the interval excludes zero for Qwen2.5-VL-7B and Gemma-3-12B only |
| R5 | Do more pairs enter or leave deferral at 60 columns than with another theme? | Yes in nine of ten comparisons; Qwen2.5-VL-7B against the monochrome theme is 3.4 points [−0.2, 7.2] |

An interval that includes zero is not evidence of equality. In R3, no reversal is left at 60 columns for the width check by definition. No correction for the number of comparisons. Bins, cut points and selected pairs are held at their sample values, so the intervals do not contain the uncertainty of choosing them.

## Files

| Path | Content |
|---|---|
| `protocol.md` | definitions, written before R2–R5 were computed |
| `code/analyze.py` | all parts; stops if R1 differs from E14 (A03) |
| `code/check.py` | second count of every row from the raw outputs, with its own parser and bootstrap |
| `code/run_all.sh` | runs both |
| `analysis/R1.csv` – `R5.csv`, `all_rows.csv` | one row per judge, parser and comparison, pooled over the pairs |
| `analysis/language_mean_rows.csv` | R2 and R5 as means of the three languages |
| `analysis/R1_cut_points.csv` | cut points and sizes of the \|c\| groups |
| `analysis/R2_no_choice_counts.csv` | pairs with c = 0 or a missing score |
| `analysis/check_sign_vs_accepted.csv` | the sign of c agrees with every accepted verdict |
| `logs/` | output of both scripts |

Parsers: `single_line` and `last_verdict`; they differ for Gemma4-12B only. Intervals: 95% percentile bootstrap over snippet source groups within language, 10,000 draws, seed 20261216.

## Rerun

From the package root (CPU, under a minute, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E17_order_rule_sensitivity/runs/20261222_main/code/run_all.sh     # E17_RUN_ALL_OK
```
