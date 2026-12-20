# E14: reanalyses of existing outputs (CPU only)

E14 makes no model call. It reanalyses the outputs of E1, E2, E7 (five-judge rendering grid), E8, E9, E9X, E12, E13, the prompt-variant runs and the original archive in 14 analyses (A01–A14), all defined in `protocol.md` before any E14 script was written (hash in `logs/protocol_frozen.sha256`). Some counts named in the protocol had been seen while the existing outputs were read, so every E14 result is exploratory. Human reference: `labels_dorn_corrected/`.

## Analyses

| Id | Question | Main inputs |
|---|---|---|
| A01 | RQ4 contrasts and 3x3 correct/incorrect/deferred transitions from the five-judge grid | E7 |
| A02 | Noise floors (rerun, sigma 1, theme, type size) and changed outcomes as excess over them | E7, E1, E13 |
| A03 | Display reversals by baseline margin tercile | E7 |
| A04 | Zero-training cue rules and a layout-only forest against the judges | E8, E1, E2 |
| A05 | Order-averaged agreement D under blur; transcription F1 against grid verdicts | E7, E9, E9X |
| A06 | Label arrangement and format x position (RQ2b) | E2, E13 |
| A07 | RQ1 same-environment image arm; image advantage by format and cue | E1, E2 |
| A08 | Noise ceiling of the human reference on the corrected labels | ratings, pair files |
| A09 | Prompt-wording range on the corrected labels | prompt-variant runs |
| A10 | What the 60-column rendering delivers to each judge | render metadata, E7 |
| A11 | Reversals among accepted decisions for the API judges | E13, E7 |
| A12 | Decision policies (Jaccard of accepted sets, screening by margin); averaging gain on the Brown pairs | E7, E12 |
| A13 | Tie rule (0.5 credit vs error) wherever random completion is the comparator | E1, E2, E3, E7, E12 |
| A14 | Snippet-pool provenance: kept vs dropped snippets | original archive, benchmark ratings |

## Files

| Path | Content |
|---|---|
| `protocol.md` | the 14 analyses as fixed before the scripts |
| `code/aNN_*.py` | one script per analysis (A04/A07 and A05/A10/A11/A12 share a library) |
| `code/check_*.py` | independent recomputations of the main numbers, sharing no code with the analyses |
| `code/run_all.sh` | runs every analysis and check |
| `code/a10_probe_grid.py`, `code/a10_probe_job.sh` | processor probe of A10 (needs each judge's Hugging Face processor files) |
| `code/estimate_noise_ceiling.py` | the split-half function of the original noise-ceiling script, unchanged, and the input paths of A08 |
| `analysis/A01/` … `analysis/A14/` | CSV tables, `validation.log` and the independent-check log of each analysis |
| `logs/` | output of the analysis runs |

## Rerun

From the package root (CPU; Python 3 with `requirements-analysis.txt`). A08 and A14 read the rater-level ratings and snippet files of the published benchmark archives, so fetch them first:

```bash
bash benchmarks/fetch_benchmarks.sh
bash E14_cpu_reanalyses/runs/20261220_main/code/run_all.sh
```

A12, A13 and their checks also read `analysis/pair_outcomes.csv` of the two E12 runs. That file joins the judges' verdicts with the Brown et al. comparison data, which this package does not redistribute; rerun the E12 analyses first (see the E12 READMEs) to recreate it.

Each step prints its success marker, for example `E14_A01_OK` or `E14_CHECK_A01_A03_OK`; the run ends with `E14_RUN_ALL_OK`.

## Notes

- Parsers: strict is primary for the grid and E2 tables, lenient for E13 and for the transcription link, as in the source experiments; the other parser is reported alongside.
- Intervals use the snippet-cluster bootstrap scheme, number of replicates and seed of each source experiment (`analysis/A13/bootstrap_inventory.csv`).
- Each analysis folder records the choices made where the protocol leaves a detail open.
