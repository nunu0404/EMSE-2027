# E21: source text in the layout of the image request

In E1 the text request and the image request differ in more than the medium. The image request gives the whole instruction, with the output format, and then the two codes; the text request puts the two codes before the output format. This run sends the source text in the order of the image request.

| Condition | Order of the message | Source of the calls |
|---|---|---|
| `I` | whole instruction, "Code A image:" + image, "Code B image:" + image | E1, stored |
| `T0` | instruction up to the output format, "Code A:" + code, "Code B:" + code, output format | E1, stored |
| `T0d` | same request as `T0`, repeated on the device of `TM` | this run (`condition` = `T0` in `raw/`) |
| `TM` | whole instruction, "Code A:" + code, "Code B:" + code | this run |

883 pairs (`E15_supplement/runs/20261221_main/inputs/pilot883.csv`), both orders, five judges: 5 x 3,532 = 17,660 calls. `TM` and `T0d` ran in one random order in one process on a 24 GB slice; the stored calls of E1 ran on a 48 GB slice. `T0` vs `T0d` shows how much the device alone changes.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen settings; the two amendments were written before any outcome was tabulated |
| `code/run_tm.py`, `code/run.sh` | runner; imports the E1 runner and changes only the message content |
| `code/run_tm_lowmem.py`, `code/run_lowmem.sh` | the same runner with less GPU memory (Gemma4-12B from call 350, Gemma-3-12B; amendment 2) |
| `raw/<judge>.jsonl`, `raw/<judge>.manifest.json` | one line per call; model revision, versions, device |
| `raw/gemma4.errors.jsonl` | the call that did not fit into memory and stopped the first Gemma4-12B process; it was repeated after the restart |
| `code/e21_analyze.py`, `code/e21_recount.py` | analysis; independent recount from the raw outputs |
| `code/run_all.sh` | runs both |
| `analysis/e21_outcome_changes.csv` | share of pairs whose outcome (snippet i, snippet j, deferred) differs between two conditions, with 95% intervals |
| `analysis/e21_condition_metrics.csv` | coverage, conditional accuracy and overall correct per condition |
| `logs/analysis.log` | output of the analysis and the recount |

The hashes in the manifests are those of the files as they were run; paths in the scripts were made relative to the package afterwards.

## Rerun

Analysis, from the package root (CPU, under a minute, after `bash benchmarks/fetch_benchmarks.sh`):

```bash
bash E21_text_layout/runs/20261222_main/code/run_all.sh     # E21_RUN_ALL_OK
```

Model calls (GPU with 24 GB; environment as for E1; `raw/<judge>.jsonl` must be moved away first, because finished calls are skipped):

```bash
EXTRA=--full-t0 bash E21_text_layout/runs/20261222_main/code/run.sh 0 qwen qwen3 internvl3_5
bash E21_text_layout/runs/20261222_main/code/run_lowmem.sh logs --full-t0 -- gemma4 gemma
```
