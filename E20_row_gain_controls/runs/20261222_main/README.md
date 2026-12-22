# E20: is the row-gain effect of a narrower canvas a property of unstable pairs?

No model call. E15 (C4) reports how often a judge reverses its choice from 80 to 60 columns by the number of wrapped rows that the chosen snippet gains over the other one. This run applies the same split to changes that leave the number of rows alone, and compares pairs with a similar score difference. Inputs: raw outputs of the five-judge grid (E7), the render metadata and the corrected labels (`labels_dorn_corrected/`).

- **Analysis 1:** the same pairs and the same split, for the change to 60 columns and for the two theme changes at 80 columns. The three themes have the same rows and the same image size for all 552 snippets.
- **Analysis 2:** the split inside three (and ten) groups of equal |score difference| at 80 columns, and the stratum-adjusted difference (Mantel-Haenszel).
- **Post hoc** (added after the results of the two analyses were known): the same split for 24 px glyphs and blur of 1, 2 and 4 px.

A narrower canvas also changes the image size, so the added rows and the resizing are not separated.

## Files

| Path | Content |
|---|---|
| `protocol.md` | definitions and reading rules, written before any number of the two analyses was computed |
| `code/e20_main.py` | both analyses; also checks that the width counts and intervals of E15 (C4) come out again |
| `code/e20_posthoc_other_changes.py` | the post hoc table |
| `code/e20_recount.py`, `code/e20_recount_posthoc.py` | independent recounts from the raw outputs (own reader, verdicts parsed again) |
| `code/run_all.sh` | runs all of the above |
| `analysis/e20_rates.csv` | reversal and deferral rates by row gain, change and group, with counts |
| `analysis/e20_differences.csv` | differences between row-gain bins, and width minus theme, with 95% intervals; `stratum` = `all` (pairs pooled), `lew` (mean of the three languages), `all4` (pairs accepted in all four conditions), `t1`-`t3` (thirds of the score difference, `t1` the smallest), `adjusted_*` (stratum-adjusted) |
| `analysis/e20_confidence_balance.csv` | mean score difference per bin inside each third |
| `analysis/e20_posthoc_other_changes.csv` | the post hoc table |
| `logs/` | output of each script |

Bins: `negative` = the snippet chosen at 80 columns gains fewer rows than the other one; `0`, `1-2`, `3+` = it gains as many, one or two more, three or more. Intervals: 95% percentile bootstrap over snippet groups within language, 10,000 draws, seed 20261221.

## Rerun

From the package root (CPU, under a minute, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E20_row_gain_controls/runs/20261222_main/code/run_all.sh     # E20_RUN_ALL_OK
```
