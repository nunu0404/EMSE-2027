# E3 with Qwen3-VL-8B as the judge

This run repeats `../20261216_main` (Qwen2.5-VL-7B) and `../20261219_gemma4` with Qwen3-VL-8B as the judge and, in the `self` route, as the transcriber. Pairs, images, routes, OCR engines and settings, prompts, decoding (BF16, greedy, seed 42), timing design (3 repeats) and the analysis are those of the earlier runs; the model is the only change. `protocol.md` was frozen before the first call (hashes in `logs/frozen_before_run.sha256`); the analysis code was hashed before any result was read (`logs/analysis_code_before_results.sha256`).

## Execution and amendment Q1
| Unit | Routes | Device |
|---|---|---|
| repeat 1, pilot | image, source, self | MIG 1g.24gb slice A |
| repeat 2, Tesseract run | image, source, self; Tesseract (3 repeats) | MIG 1g.24gb slice B |
| repeat 3 | all six routes | MIG 2g.48gb, 8 cores |
| repeats 1 and 2, rerun (amendment Q1) | RapidOCR, EasyOCR, EasyOCR + preprocessing | MIG 2g.48gb, 8 cores |
| merge and `self_strip` | — | MIG 2g.48gb |

Repeats 1 and 2 first ran on hosts without `libGL.so.1`, so OpenCV could not be imported and the three OpenCV-based OCR routes returned `engine_error` for every image. The pre-specified OCR identity check found this before any analysis output was written. Amendment Q1 (`protocol_amendment_Q1_container_ocr.md`, hashed in `logs/amendment_Q1_before_run.sha256`) reran only those routes with the unchanged runner on the device of repeat 3 (`code/q1_prepare.py`, `code/q1_ocr_job.sh`, `code/q1_merge_job.sh`, `code/e3_merge_reps_q1.py`; `logs/q1_prepare.json`). The failed outputs are not shipped.

After the rerun, all 6,048 external OCR transcripts equal those of the Qwen2.5 and Gemma4 runs byte for byte (`ocr_identity/`). Repeats 1 and 2 (same device class) give identical outputs; repeat 3 (48 GB) differs in the logits of almost all calls and in the chosen snippet for 73 image, 35 self-transcription and 11 source pairs out of 900. The route means change by less than one point (`analysis_plus_dornfix/per_repeat.csv`, `validation.log`). Route timings are reported per device (`analysis_plus_dornfix/timing.csv`): image, source and self of repeats 1 and 2 were timed on 24 GB slices, everything else on 48 GB slices, and Tesseract only on 24 GB slices.

## Files
| Path | Content |
|---|---|
| `protocol.md`, `protocol_amendment_Q1_container_ocr.md` | frozen protocol; amendment Q1 |
| `code/e3_run.py`, `code/e3_run_split.py`, `code/e3_run_tess.py`, `code/e3_self_strip.py` | copies of the earlier runners; changed lines in `code/diff_vs_20261216_main.txt`, `code/diff_vs_20261219_gemma4.txt` |
| `code/pilot_gate.py`, `code/e3_merge_reps.py`, `code/e3_merge_reps_q1.py` | technical pilot gate; merge of the repeats into `raw/` (`raw/split_merge.json`; Q1 change in `code/diff_merge_q1.txt`) |
| `code/post/` | post-run analysis chain, a copy of the Gemma4 run's (`code/post/DIFF_vs_20261216_main.txt`) |
| `pilots/p1/` | pilot (technical gate only; not a result) |
| `raw/`, `raw_tess/` | merged main run with `self_strip`; Tesseract run |
| `derived_plus/`, `forest*/`, `legibility*/`, `analysis*/` | as in `../20261216_main` (see its README) |
| `ocr_identity/` | OCR transcripts compared with the Qwen2.5 run |
| `forest_vs_20261216_main/`, `forest_vs_20261219_gemma4/` | forest predictions equal the earlier runs' where the input text is the same |
| `comparison_vs_20261216_main/`, `comparison_vs_20261219_gemma4/` | judges side by side per route with the paired difference (same pairs, same bootstrap weights); descriptive |
| `post_logs/` | step logs of `run_all_job.sh`; in `6_dornfix_rf.log` the 3,284,887 repeated scikit-learn warnings of the original job are replaced by one note line (the filter `run_all_job.sh` applies when it prints the log) |

Folders ending in `_dornfix` hold the analysis with the corrected human labels (`labels_dorn_corrected/`); `_dornfix_original` repeats it with the original labels and must equal the plain folders.

The `forest*/` folders hold the forest with the folds of the preliminary study. The final values of the forest on transcripts are in `E22_transcript_forest/`, which uses the forest of RQ3a.

## Rerun
CPU, from the package root; needs the Qwen2.5-VL tokenizer in the Hugging Face cache (token error rate yardstick) and the shipped `../20261216_main` and `../20261219_gemma4` outputs. The job refuses to write into existing output folders, so move the shipped ones aside first.

```bash
R=E2_E6/E3/runs/20261220_qwen3
bash $R/code/post/run_all_job.sh     # E3_POST_ALL_OK
```

Model calls (GPU) need the rendered images, which are not shipped: `code/e3_run_split.py --only-repeat N --out raw_repN` for N = 1, 2, 3, then `code/e3_merge_reps.py` and `code/e3_self_strip.py --raw raw`; `code/e3_run_tess.py` for the Tesseract run. OpenCV needs `libGL.so.1` on the host.

## Notes
- Tesseract and fence removal are post hoc routes, outside the Holm family, as in the earlier runs.
- Comparisons with the other judges are descriptive; no new test family is added.
