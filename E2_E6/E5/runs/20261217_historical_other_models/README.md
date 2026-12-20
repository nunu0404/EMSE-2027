# E5 historical contrasts: five primary models

This run applies the historical RQ3 contrasts to the five primary models (Qwen2.5-VL-7B, Qwen3-VL-8B, Gemma-3-12B, Gemma4-12B, InternVL3.5-8B) under one setup. The inputs are 300 base snippets (100 each in CUDA, Java and Python) in four variants (golden, ugly_gold, beautiful_trash, ugly_trash), giving 1,800 contrasts. Each contrast is judged in both orders, so each model makes 3,600 calls (18,000 in total). The calls file is the one in `../20261217_gemma4_historical/calls/e5h_calls.jsonl`, used without changes. Runner, decoding and parsing are the same as in E5, and all five models ran on the same 48 GB GPU. The protocol is fixed in `protocol.md`. Its Addendum 1 adds Gemma4-12B and Qwen2.5-VL-7B to the run so that all five models share one setup. Code corruption is confounded with rendering in these contrasts, so they are reported only as historical contrasts.

## Files

| Path | Content |
|---|---|
| `protocol.md` | Frozen protocol and Addendum 1 |
| `raw/<model>__e5h_calls.jsonl` | Raw model outputs, one line per call; `.manifest.json` records the calls-file hash and the sessions |
| `code/rq3h5_analyze.py` | Analysis: target-consistent, opposite-consistent, order-discordant and invalid counts per model and contrast, strict and lenient parser |
| `code/two_more_job.sh` | Model calls for Gemma4-12B and Qwen2.5-VL-7B |
| `code/analyze_job.sh` | Runs the analysis, then reruns the 48 GB analysis of `../20261216_main` |
| `analysis/` | `summary.csv`, `pair_level.csv`, `exclusions.csv`, `validation.log` |

The contrast definitions are read from `original_archive/data/rq3_variants/rq3_contrast_manifest.csv`.

## Rerun

Analysis (CPU), from the package root:

```
python3 E2_E6/E5/runs/20261217_historical_other_models/code/rq3h5_analyze.py
```

On success, `analysis/validation.log` ends with `RQ3H5_OK`.

Model calls (GPU) need the rendered images under `original_archive/images/rq3_variants/`. These are not shipped because they show benchmark code.

```
C=E2_E6/E5/runs/20261217_gemma4_historical/calls/e5h_calls.jsonl; R=E2_E6/E5/runs/20261217_historical_other_models
for m in qwen3 gemma internvl3_5; do bash E2_E6/common/run_job.sh $m $C $R/raw; done
bash $R/code/two_more_job.sh
```

## Notes

- `validation.log` also compares the outputs with two earlier runs as replication checks: the Gemma4 run in `../20261217_gemma4_historical` (24 GB GPU) and the archived Qwen2.5-VL RQ3 calls in `original_archive/results/rq3_content_vs_appearance/`. Neither earlier run feeds the five-model table.
