# E23: pair outcomes of the API models and of the open judges on the same pairs

No model call; post hoc. E13 reports single verdicts at a fixed order. This run counts, for the three API models, how often the outcome of a pair changes between two requests, and gives the same measures for the five open judges on the same 883 pairs (Java 283, Python 300, CUDA 300).

## Results

Counts and percentages with 95% intervals, pooled over the pairs, last-verdict parser. `changed`: of 883 pairs. `reversed`: of the pairs accepted in both conditions. No interval is given for zero counts.

| Model | Text vs image, changed | reversed | 80 vs 60 columns, changed | reversed | Identical request, changed |
|---|---|---|---|---|---|
| Opus 5.5 | 245, 27.7 [22.1, 33.6] | 74/647, 11.4 [7.2, 16.3] | 175, 19.8 [15.3, 24.8] | 58/714, 8.1 [4.9, 12.0] | 38, 4.3 [2.3, 6.7] |
| Haiku 5.5 | 323, 36.6 [30.7, 42.6] | 92/601, 15.3 [9.9, 21.4] | 293, 33.2 [27.5, 39.0] | 48/583, 8.2 [4.7, 12.4] | 145, 16.4 [12.3, 21.0] |
| Sol 6.2 | 259, 29.3 [23.8, 35.0] | 80/672, 11.9 [7.7, 16.7] | 203, 23.0 [17.9, 28.4] | 73/728, 10.0 [6.4, 14.3] | 50, 5.7 [3.2, 8.6] |
| Qwen2.5 | 460, 52.1 [45.9, 58.2] | 90/399, 22.6 [15.0, 30.9] | 207, 23.4 [18.6, 28.7] | 8/394, 2.0 [0.2, 5.0] | 0 |
| Qwen3 | 378, 42.8 [36.5, 49.3] | 81/512, 15.8 [10.3, 22.2] | 295, 33.4 [27.7, 39.2] | 44/491, 9.0 [4.6, 14.4] | 0 |
| Gemma-3 | 428, 48.5 [42.2, 54.7] | 73/438, 16.7 [10.7, 23.6] | 305, 34.5 [28.3, 41.1] | 50/561, 8.9 [4.9, 14.0] | 0 |
| Gemma4 | 366, 41.4 [35.0, 47.8] | 133/624, 21.3 [15.5, 27.6] | 253, 28.7 [23.1, 34.6] | 63/656, 9.6 [5.8, 14.0] | 0 |
| InternVL3.5 | 396, 44.8 [38.5, 51.5] | 69/478, 14.4 [8.8, 21.2] | 282, 31.9 [26.3, 37.6] | 32/447, 7.2 [3.5, 11.9] | 0 |

- **API models.** Text against image, 80 against 60 columns and the unblurred against the blurred image (blur4) each change more outcomes than repeating the same request; the intervals of the excess lie above zero for all three models. Width: 15.5 points [11.1, 20.4] (Opus 5.5), 16.8 [11.0, 22.7] (Haiku 5.5), 17.3 [12.3, 22.7] (Sol 6.2).
- **Label swap.** The excess lies above zero for Opus 5.5 and Haiku 5.5; for Sol 6.2 the interval includes zero (0.8 points [-2.4, 3.9]).
- **Refusals.** Opus 5.5 declined at least one request for 58 pairs, all CUDA; they count as missing verdicts. The values without these pairs are in the table and lead to the same statements.

## Limits

- The text request of E13 is the text prompt of E1: the code precedes the output format, while in the image request the output format precedes the images (`code/layout.py`). The text-image columns therefore combine input format and layout (see E21).
- The API models ran with low reasoning effort and the providers' default sampling, the open judges with greedy decoding. No test compares the two groups.
- The providers do not disclose the model sizes, so nothing here shows how the effects depend on size.
- Width changes the image size as well.
- With the single-line parser only 13-32 pairs per comparison are accepted in both conditions for Haiku 5.5; those rows describe format compliance.

## Files

| Path | Content |
|---|---|
| `protocol.md` | definitions, written before the intervals were computed |
| `analysis/pair_outcomes_api_and_open.csv` | one row per model, comparison, parser, set of pairs, scope and measure: numerator, denominator, estimate, interval, and the five counts |
| `code/outcomes.py` | writes the table from the raw outputs of E1, E2, E7, E13 and E15 |
| `code/check.py` | second count with its own parser, label mapping, source groups and bootstrap seed; compares with E21 and E14 (A11) |
| `code/layout.py` | order of the parts of the E13 requests |
| `logs/` | output of the three scripts |

- `scope`: `pooled`, `language_mean` (three languages with equal weight; its numerator and denominator are the pooled counts) or one language.
- `excess over repeat`: share changed minus the share changed when the same request was repeated, paired by pair. It counts pair outcomes; the `excess_flip` rows of E13 count single verdicts at a fixed order, so the two differ.
- `runs`: the run that the row was read from. Four rows have no estimate because one language has no pair accepted in both conditions.
- Intervals: 95% percentile bootstrap over snippet source groups within language, 10,000 draws. No correction for the number of comparisons.

## Rerun

From the package root (CPU, about a minute, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E23_api_and_open_models/runs/20261222_main/code/run_all.sh     # E23_RUN_ALL_OK
```
