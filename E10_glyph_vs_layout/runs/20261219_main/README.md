# E10: glyph cues versus layout cues

This run asks how much of a judge's verdict on two code screenshots depends on the characters themselves and how much on the layout (line lengths, indentation, blank lines, wrapping, colour pattern). Each of the 552 RQ2 snippets is shown on three screens, all rendered with the RQ2 baseline settings (Monokai dark, 20 px, wrap 80, line numbers):

- **original**: the RQ2 baseline image;
- **mask**: every non-whitespace character replaced by a solid block of the same width and colour, so layout and colour pattern stay and every character is gone;
- **shuffle**: the non-whitespace characters of each source line permuted in place (seeded per snippet and line), so layout, colour pattern and the characters of each line stay and words and identifiers are gone.

Two judges, Qwen2.5-VL-7B and Gemma4-12B, compare the 3,000 RQ2 pairs in both orders on each screen: 18,000 calls per judge, BF16, greedy decoding, batch 1, seed 42, prompt P0. All three screens of a judge ran on the same runner, environment and device type. The design is frozen in `protocol.md`; amendment 1 (`protocol_amendment_1_dornfix.md`, written before any judge call) adds the corrected Dorn-Java labels.

## Files

| Path | Content |
|---|---|
| `protocol.md`, `protocol_amendment_1_dornfix.md` | frozen design and amendment 1 |
| `code/e10_render.py` | renders the mask and shuffle screens through a hook on the unchanged package renderer and runs the render checks |
| `code/e10_prepare.py` | builds the call files `calls/c0_original.jsonl`, `c1_mask.jsonl`, `c2_shuffle.jsonl` and the pilot calls |
| `code/worker24.sh`, `code/launch_slice.sh` | run the units of `calls/queue.txt` on one GPU each (one unit = one judge x one screen, 6,000 calls) |
| `code/pilot_check.py` | pilot gate (one record per pilot call); pilot calls are not analysed |
| `code/e10_analyze.py`, `code/e10_independent_check.py`, `code/analyze_job.sh` | analysis, recomputation sharing no code with it, and the job that runs both |
| `code/dornfix/` | the same analysis reading the corrected labels, `compare_identity.py`, and `DIFF.txt` against the frozen scripts |
| `code/make_synthetic.py` | synthetic outputs used to test the analysis before the run |
| `audit/` | `render_checks.json` (all checks passed), `render_metadata.csv` (layout record and image hash of every screen) |
| `calls/` | frozen call files (`frozen.json` holds their hashes) |
| `pilot/` | pilot outputs and `pilot_summary.txt` |
| `raw/` | judge outputs `<judge>__c<n>_<screen>.jsonl` and manifests (device, software versions) |
| `analysis/`, `analysis_dornfix/`, `analysis_dornfix_original/` | generated outputs |
| `logs/` | hashes of protocol and code at the freeze and at amendment 1, worker logs |

`analysis_dornfix/` uses the corrected human labels (`labels_dorn_corrected/`; 62 Java pairs drop out, 2,938 remain) and is the analysis reported in the paper. `analysis_dornfix_original/` repeats it with the original labels; `compare_identity.py` checks that every value equals `analysis/`.

Outputs per judge, parser and screen (`screen_metrics.csv`): S (share of pairs not accepted), conditional accuracy, E, D, AA/BB counts and first-position rate; `contrasts.csv` (mask - original, shuffle - original, mask - shuffle, Holm within judge x parser x language-or-mean x metric); `against_chance.csv`; `flips.csv` (verdict changes between screens); `replication_original_vs_e7.csv` (original screen against the E7 runs of the same judges). Intervals: snippet-cluster bootstrap, B = 10,000, seed 20261216.

## Rerun

From the package root (CPU):

```bash
P=E10_glyph_vs_layout/runs/20261219_main
bash $P/code/analyze_job.sh                                  # prints E10_ANALYZE_JOB_OK
bash $P/code/dornfix/analyze_job_dornfix.sh original         # prints E10_DORNFIX_JOB_OK
(cd $P && python3 code/dornfix/compare_identity.py analysis analysis_dornfix_original)   # prints IDENTITY_OK
bash $P/code/dornfix/analyze_job_dornfix.sh corrected        # prints E10_DORNFIX_JOB_OK
```

Judge calls (GPU): `bash $P/code/worker24.sh <CUDA device id>` takes the units of `calls/queue.txt` in order. The screens are not shipped because they show benchmark code; `bash $P/code/render_job.sh` rebuilds them from the restored snippets (`benchmarks/fetch_benchmarks.sh`) with the package renderer, and `images/inputs.sha256` lists their hashes. Its identity check compares against the RQ2 baseline images, which are not shipped either (as in E7).

## Notes

- The calls ran on two 24 GB GPU slices; GPU slice size is not a factor, and each unit ran whole on one slice. The original screen reproduces the E7 runs of the same judges (`replication_original_vs_e7.csv`).
- A screen the judge has never seen may change its behaviour apart from what it shows. Parse failures, AA/BB counts and the first-position rate are therefore reported for every screen.
