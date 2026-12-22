# E9 extension: transcription accuracy of InternVL3.5-8B

This run repeats E9 for InternVL3.5-8B (`OpenGVLab/InternVL3_5-8B-HF`, revision 741a7d03, BF16, greedy, seed 42). The model transcribes each of the 552 snippet images at baseline and at Gaussian blur σ 1, 2 and 4 (2,208 calls, plus a 60-call pilot) with the prompt, images, token-F1 scoring and 2,048-token limit of `../20261218_main`; each transcript is linked to the model's own pairwise verdicts from the E7 five-model grid. Like the E9 main run, it is an exploratory control. The frozen plan is `protocol.md`; `protocol_amendment_1_dornfix.md` adds scoring with the corrected Dorn-Java labels, and `protocol_amendment_2_split.md` splits the main calls into 16 chunks on two GPUs, merged in the frozen call order.

## Files

| Path | Content |
|---|---|
| `protocol.md`, `protocol_amendment_*.md` | Frozen plan and its two amendments |
| `calls/` | Frozen call files (2,208 main, 60 pilot) and `frozen.json` (prompt, limit, hashes) |
| `raw/` | 2,208 transcripts in the frozen call order; `.merge.json` lists chunk outputs, SHA-256 and devices |
| `pilot/raw/` | 60 pilot transcripts (timing only, not analysed) |
| `audit/internvl3_5_single_vs_pair_preprocessing.json` | Each image gets the same pixel tensor alone and inside a pair (`code/preproc_job.sh`) |
| `code/` | Call builder `e9x_prepare.py`, model-call and merge scripts, `e9x_analyze.py`, `e9x_independent_check.py`, corrected-label copies with their diff (`dornfix/`), `csvlimit/` |
| `analysis/`, `analysis_dornfix/`, `analysis_dornfix_original/` | Transcript- and pair-level tables, state transitions, failure table, archived-totals check, validation and independent-check logs |
| `logs/` | SHA-256 lists of files frozen before the run and before each amendment, files added later, and the first analysis output |

`analysis_dornfix/` uses the corrected human labels (`labels_dorn_corrected/`) and is the analysis reported in the paper; `analysis_dornfix_original/` repeats it with the original labels, and its script checks that every value equals `analysis/` (`identity_comparison.log`).

## Rerun

Analysis (CPU, Python 3 with `requirements-analysis.txt`; `PYTHON` selects the interpreter), from the package root:

```
bash E9_self_legibility/runs/20261219_internvl3_5/code/analysis_csvlimit_job.sh
```

It prints `E9X_ANALYSIS_JOB_OK` and `E9X_RERUN_IDENTICAL_ANALYSIS` and ends with `E9X_DORNFIX_JOB_OK`. It reads `E7_rq2_fullgrid_gemma4/runs/20261217_other_models/`, `E9_self_legibility/inputs/legibility.py` and `labels_dorn_corrected/`.

Model calls (one GPU): `bash E9_self_legibility/runs/20261219_internvl3_5/code/run_job.sh` runs the pilot and the main calls through `E2_E6/common/run_calls.py`, resuming by call id, so move the shipped `raw/` and `pilot/raw/` aside first. It needs the rendered images, which are not shipped because they show benchmark code.

## Notes

- The shipped transcripts come from two concurrent `code/split_job.sh` runs merged by `code/e9x_merge.py` (amendment 2); `code/run_job.sh` is the frozen single-GPU script with the same calls and settings.
- One transcript (`rq0_0150`, σ 4) reached 2,048 tokens without an end token and has 137,302 characters, above Python's default csv field size limit, at which the first analysis run stopped. `code/analysis_csvlimit_job.sh` reruns the unchanged `code/analyze_job.sh` and `code/dornfix/dornfix_job.sh` with `code/csvlimit/` on `PYTHONPATH`, which raises that limit; the rerun's `analysis/` is identical to the first run's (`logs/analysis_first_run.sha256`).
- Two hash lists in `logs/` also name working files that are not shipped; `sha256sum -c --ignore-missing` checks the rest.
- In four transcripts of strongly blurred images (σ 4) the model wrote made-up e-mail addresses. They are masked in `raw/internvl3_5__main_internvl3_5.jsonl` and in the `transcript` column of `transcript_level.csv` with fillers of the same length, chosen so that every transcript measure stays the same.
