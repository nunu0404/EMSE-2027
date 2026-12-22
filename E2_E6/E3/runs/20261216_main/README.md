# E3: direct image judging vs. transcribe-then-judge

The run compares judging readability from the code image with judging a transcript of it, in quality and cost. Qwen2.5-VL-7B-Instruct (BF16, greedy) judges the 900 E2 pairs (`../../jobs.csv`, 504 snippets, images in `../../images.csv`) in both orders through six routes: `image`, `source`, `rapid` (RapidOCR), `easy` and `easy_pre` (EasyOCR without and with pre-processing) and `self` (the model's own transcript); 3 repeats give 32,400 judge calls. `protocol.md` was frozen before the main run: amendment 1 fixes the RapidOCR thread count, amendment 2 adds `self_strip` (`self` transcripts without the outer Markdown fence), amendment 3 changes the device, amendment 4 adds a Tesseract route (`tess`), addendum 5 adds a legibility data set. `self_strip` and `tess` are post hoc routes, outside the Holm family of pre-specified contrasts.

## Files
| Path | Content |
|---|---|
| `protocol.md` | frozen protocol with amendments |
| `code/e3_run.py`, `code/e3_run_tess.py`, `code/e3_self_strip.py` | model calls: six routes, `tess`, `self_strip` |
| `code/e3_analyze.py`, `code/e3_merge_extra.py`, `code/e3_supplement.py`, `code/e3_legibility.py` | analysis, merge of post hoc rows, supplementary contrasts, legibility data set |
| `code/*_job.sh`, `code/dornfix/` | wrappers; label-corrected copies and checks |
| `raw/`, `raw_tess/` | calls, transcripts, manifests (main run with `self_strip`; Tesseract run) |
| `derived_plus/`, `raw_SHA256SUMS.txt` | main and post hoc rows merged; raw-file hashes |
| `pilots/` | 40-pair pilots, not part of the results |
| `forest*/` | fixed source-feature random forest (`code/e3_forest.py`): predictions, refit check |
| `analysis*/` | `analysis/` frozen routes; `analysis_plus/` with post hoc routes; `analysis_recheck/` must equal `analysis/`; `analysis_supplement/` |
| `legibility/`, `legibility_tess/` | per-image transcript error rates |

Folders ending in `_dornfix` hold the analysis with the corrected human labels (`labels_dorn_corrected/`), which is the analysis reported in the paper; `_dornfix_original` repeats it with the original labels, and its job checks that every value equals the plain folder. `forest*_dornfix*/` and `analysis_supplement_dornfix_rf*/` repeat this for a forest refit on corrected Dorn-Java ratings.

The `forest*/` folders hold the forest with the folds of the preliminary study. The final values of the forest on transcripts are in `E22_transcript_forest/`, which uses the forest of RQ3a.

## Rerun
CPU, from the package root; `e3_analyze.py` needs the Qwen2.5-VL tokenizer in the Hugging Face cache.

```bash
R=E2_E6/E3/runs/20261216_main
bash $R/code/post_main_job.sh            # E3_ANALYZE_DONE
bash $R/code/final_chain_job.sh          # SAME ..., SUPPLEMENT_OK in analysis_supplement/validation.log
bash $R/code/dornfix/dornfix_job.sh      # IDENTITY PASS, DORNFIX_CHECK_OK, DORNFIX_JOB_END rc=0
bash $R/code/dornfix/dornfix_rf_job.sh   # RF_GATE_PASS, RF_CORRECTED_PASS, DORNFIX_RF_JOB_END rc=0
```

Model calls (GPU) need the rendered images, not shipped because they show benchmark code, and the EasyOCR weights (hashes in `raw/manifest.json`). Finished keys in an existing output folder are skipped.

```bash
bash $R/code/run_job.sh <out>; bash $R/code/self_strip_job.sh <out>; bash $R/code/run_tess_job.sh <out_tess> --routes tess,source
```

## Notes
- The run used a 48 GB partition of an RTX PRO 6000 Blackwell, not the full GPU of protocol §2 (amendment 3); timings are compared only within E3.
- Transcripts come from wrap-80 renders, not the wrap-60 renders of the OCR runs in `original_archive/`.
