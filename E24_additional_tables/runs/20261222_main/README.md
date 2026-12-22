# E24: three additional tables from stored outputs

No model call; post hoc. Each table restates stored outputs of another run in a form that its folder does not contain.

| Table in `analysis/` | Content | Inputs |
|---|---|---|
| `layout_matched_text.csv` | deferral and yield of the text and image requests on the 883 pairs, and their paired differences (`second` minus `first`, points) | E21 and E1 raw outputs |
| `forest_judge_overlap.csv` | for each judge and language, n = pairs accepted by the order check; how many of the n pairs that the source forest separates most were also accepted, or are among the n largest averaged margins of the judge | `RQ3a_source_forest/`, RQ1 pair files |
| `prompt_wording.csv` | deferral and yield under four prompt wordings on the 2,938 pairs, both parsers | `results/prompt_variants/raw_calls/`; P0 is the archived RQ2 run |

## Results

- **Equal layouts.** When the text request has the layout of the image request, the intervals of the differences in deferral and in yield between text and image include zero for all five judges. With the layout of E1 the deferral differs for Qwen2.5-VL-7B (21.5 points [13.7, 29.2]) and Gemma-3-12B (−20.6 [−28.0, −13.2]) on the same pairs. The intervals are wide (883 pairs) and do not show equality.
- **Overlap.** The pairs that the forest would decide and the pairs that a judge accepts overlap by little more than two independent choices of the same size would (for example 2,730 against 2,614.3 for Qwen2.5-VL-7B).
- **Prompt wording.** Deferral ranges from 24.2% to 47.8% for Qwen2.5-VL-7B and from 14.5% to 22.6% for Gemma4-12B (last-verdict parser; 15.1% to 24.6% with the single-line parser).

## Definitions

- A pair is accepted if both orders give a verdict for the same snippet, otherwise deferred. Yield: accepted and equal to the human preference, over all pairs.
- Parsers: `single-line` = the whole output is one verdict line; `last-verdict` = the last verdict in the output.
- Columns ending in `_mean` weight the three languages equally, `_pooled` weight the pairs equally. Intervals (`_lo_`, `_hi_`): 95% percentile bootstrap over snippet source groups within language, 10,000 draws, seed 20261222 (the scheme of E21).
- `text, E1 layout (24 GB)` is the E1 text request repeated on the device of the matched-layout text request; `(48 GB)` is the E1 run itself. The image request ran on 48 GB slices.
- Expected overlap of two independent choices of n out of N pairs: n²/N, summed over the languages. Ties of the ranking are broken by the pair identifier.

`code/tables.py` writes the tables, `code/check.py` counts them again from the raw files in another way.

## Rerun

From the package root (CPU, under a minute, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E24_additional_tables/runs/20261222_main/code/run_all.sh     # E24_RUN_ALL_OK
```
