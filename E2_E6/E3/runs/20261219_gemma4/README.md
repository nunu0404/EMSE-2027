# E3 with Gemma4-12B as the judge

This run repeats `../20261216_main` (Qwen2.5-VL-7B) with Gemma4-12B (`google/gemma-4-12B-it` @ 707f0a3b…) as the judge and, in the `self` route, as the transcriber. Pairs, images, routes, OCR engines and settings, prompts, decoding (BF16, greedy, seed 42), timing design (3 repeats) and the analysis are those of the Qwen2.5 run; the model is the only change. `protocol.md` was frozen before the first call (hashes in `logs/frozen_before_run.sha256`). Amendment G1 (`protocol_amendment_G1_split.md`, written before any call) runs the three repeats as separate processes on two GPU slices of the same class and merges them; it changes execution only.

## Files
| Path | Content |
|---|---|
| `protocol.md`, `protocol_amendment_G1_split.md` | frozen protocol; amendment G1 (split by repeat) |
| `code/e3_run.py`, `code/e3_run_split.py`, `code/e3_run_tess.py`, `code/e3_self_strip.py` | copies of the Qwen2.5 run's runners; changed lines in `code/diff_vs_20261216_main.txt` and `code/diff_split_vs_e3_run.txt` |
| `code/pilot_gate.py`, `code/e3_merge_reps.py` | technical pilot gate; merge of the three repeats into `raw/` (`raw/split_merge.json`) |
| `code/run_job.sh`, `code/run_tess_job.sh` | single-job main run (replaced by the split, see amendment G1); Tesseract run |
| `code/post/` | post-run analysis: copies of the Qwen2.5 run's analysis chain (`code/post/DIFF_vs_20261216_main.txt` lists every changed line: run folder, Gemma4 verdict token ids) plus `ocr_identity_check.py`, `forest_vs_reference_check.py`, `compare_with_qwen25.py`, `precheck_raw.py`, `run_all_job.sh` |
| `logs/analysis_code_before_results.sha256` | hashes of `code/post/`, written before the main run had finished |
| `pilots/p1/` | 40-pair pilot (technical gate only; not a result) |
| `raw/`, `raw_tess/` | merged main run with `self_strip`; Tesseract run |
| `derived_plus/`, `forest*/`, `legibility*/`, `analysis*/` | as in `../20261216_main` (see its README) |
| `ocr_identity/` | OCR transcripts compared byte for byte with the Qwen2.5 run (all 6,048 identical) |
| `forest_vs_20261216_main/` | forest predictions equal the Qwen2.5 run's where the input text is the same |
| `comparison_vs_20261216_main/` | both judges side by side per route, with the paired difference (same pairs, same bootstrap weights); descriptive |
| `post_logs/` | step logs of `run_all_job.sh` |

Folders ending in `_dornfix` hold the analysis with the corrected human labels (`labels_dorn_corrected/`); `_dornfix_original` repeats it with the original labels and must equal the plain folders.

The `forest*/` folders hold the forest with the folds of the preliminary study. The final values of the forest on transcripts are in `E22_transcript_forest/`, which uses the forest of RQ3a.

## Rerun
CPU, from the package root; needs the Qwen2.5-VL tokenizer in the Hugging Face cache (token error rate yardstick) and the shipped `../20261216_main` outputs. The job refuses to write into existing output folders, so move the shipped ones aside first.

```bash
R=E2_E6/E3/runs/20261219_gemma4
bash $R/code/post/run_all_job.sh     # E3_POST_ALL_OK
```

Model calls (GPU, one 48 GB slice and 8 cores per process) need the rendered images, which are not shipped: `code/e3_run_split.py --only-repeat N --out raw_repN` for N = 1, 2, 3, then `code/e3_merge_reps.py` and `code/e3_self_strip.py --raw raw`; `code/run_tess_job.sh` for the Tesseract run.

## Notes
- Repeats 1 and 2 overlapped in time on two 48 GB slices (amendment G1); route timings come from one process each.
- Comparisons with Qwen2.5 are descriptive; no new test family is added.
