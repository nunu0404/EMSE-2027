# E9 Self-legibility: transcription of the blurred RQ2 images

E9 tests whether the change in a model's pairwise verdicts under Gaussian blur goes with a change in how well the same model reads the same images. InternVL3-8B and Gemma4-12B, each through the input pipeline of its archived RQ2 verdicts, transcribe 552 snippets (Java 313, Python 119, CUDA 120) on four screens (baseline, blur sigma 1, 2, 4 px): 4,416 transcriptions, scored by token F1 against the source and linked to the archived verdicts on the 3,000 RQ2 pairs (24,000 pair-condition keys). The design is fixed in `protocol.md`; its Amendment 1 sets the generation limit (2,048 tokens) after the pilot and records the device change and the input checks.

## Files

| Path | Content |
|---|---|
| `protocol.md` | Frozen protocol with Amendment 1 |
| `../../inputs/` | `jobs.csv` (transcription jobs), `pairs.csv` (RQ2 pairs), `legibility.py` (token rule, bootstrap) |
| `calls/` | Call lists and frozen settings of the pilot and the main run (2,208 calls per model) |
| `raw/` | Main-run transcriptions with per-call metadata, and run manifests |
| `pilot/` | Pilot transcriptions (60 per model, not part of the results), their analysis, InternVL3-8B replay gate |
| `audit/gemma4_single_vs_pair_preprocessing.json` | Gemma4 check: same pixel tensor alone and inside a pair |
| `logs/` | Logs of the pilot and main runs |
| `code/` | Preparation, InternVL3-8B runner, analysis, independent check, job scripts |
| `code/dornfix/` | Analysis copies reading the labels from `LABEL_DIR`, identity comparison, Java cross-check; `DIFF.txt` lists the changes |
| `analysis/`, `analysis_dornfix/`, `analysis_dornfix_original/` | Transcript scores and contrasts, pair-level states, transitions, failure table, archived-totals check, logs |

`analysis_dornfix/` holds the analysis with the corrected human labels (`labels_dorn_corrected/`), which is the analysis reported in the paper. `analysis_dornfix_original/` repeats it with the original labels, and its job checks that every value equals `analysis/`.

## Rerun

From the package root (CPU; reads `original_archive/`):

```
bash E9_self_legibility/runs/20261218_main/code/analyze_job.sh          # analysis/validation.log ends with E9_ANALYZE_OK
bash E9_self_legibility/runs/20261218_main/code/check_job.sh            # prints E9_CHECK_OK
bash E9_self_legibility/runs/20261218_main/code/dornfix/dornfix_job.sh  # prints E9_DORNFIX_JOB_OK
```

Model calls, one GPU per model, resumable by call id:

```
R=E9_self_legibility/runs/20261218_main
bash $R/code/run_internvl3_job.sh $R/calls/main_internvl3.jsonl $R/raw
bash E2_E6/common/run_job.sh gemma4 $R/calls/main_gemma4.jsonl $R/raw
```

They need the rendered images (`original_archive/images/rq2_perturbation/`), which are not shipped because they show benchmark code, and the model snapshots at the revisions in `protocol.md`.

## Notes

- The InternVL3-8B pipeline crops every image to a centred 448 x 448 square, as in the archived verdicts, so a non-square image is only partly visible.
- Both models ran on 24 GB GPU partitions, not the 48 GB stated in protocol section 10 (Amendment 1).
- `code/e9_run_internvl3.py` loads the archived InternVL3 judge code (`run_logit_pilot.py`, `run_judge_pairs.py`), which is not part of this package.
- With the corrected labels the archived-totals check covers Python and CUDA only; the Java cells are checked against `results/dorn_java_realign/tables/rq2_all_metrics_realigned.csv` (`code/dornfix/crosscheck_realigned_java.py`).
- In seven InternVL3-8B transcripts of strongly blurred images (σ 4) the model wrote made-up e-mail addresses. They are masked in `raw/internvl3__main_internvl3.jsonl` and in the `transcript` column of `transcript_level.csv` with fillers of the same length, chosen so that every transcript measure stays the same.
