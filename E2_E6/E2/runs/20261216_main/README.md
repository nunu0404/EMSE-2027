# E2: first-position versus A/B-label preference, image and source

This run separates a judge's preference for the snippet shown first from its preference for the snippet labelled A. Each of the 900 pairs in `E2_E6/E2/jobs.csv` (3 languages × 3 rating-gap strata × 100 pairs) is judged in 8 calls: code order (XY, YX) × label placement (first snippet labelled A or B) × route (rendered image or source text), 7,200 calls per model. Qwen2.5-VL-7B and Gemma-4-12B are pre-specified; Qwen3-VL-8B, Gemma-3-12B and InternVL3.5-8B are the protocol's extension on the same calls file (36,000 calls). `protocol.md` fixes the sample, prompt, estimands and statistics; there are no amendments.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen design, prompt, estimands, statistics |
| `calls/` | `e2_calls.jsonl` (7,200 calls), `frozen.json` (hashes), `examples/` (the eight prompts of one pair) |
| `raw/<model>__e2_calls.jsonl`, `.manifest.json` | one line per call (raw output, strict and lenient choice, verdict logits, input audit); run environment |
| `analysis/`, `analysis_lenient/` | strict parser (primary) and lenient parser (sensitivity): pair-level values, cells, summary with bootstrap intervals, `tables.tex`, `figure_data.csv`, `validation.log` |
| `analysis_dornfix/`, `analysis_lenient_dornfix/`, `analysis_dornfix_original/`, `analysis_lenient_dornfix_original/` | the same analyses with corrected and with original human labels |
| `audit/` | label positions in the rebuilt model inputs of the image calls (Qwen2.5, Qwen3, InternVL3.5) |
| `report/independent_check.log` | recomputation of the effects from the raw files without the analysis code |
| `code/` | calls builder (`e2_prepare.py`), estimands (`e2_lib.py`), mock-judge tests (`test_e2.py`), analysis, independent check, label audit, placement pilot, job scripts; `dornfix/` copies with `DIFF.txt` |
| `E2_E6/E2/jobs.csv`, `scoring_ONLY.csv`, `images.csv`, `inputs.sha256` | shared inputs: pairs, answer key (read only by the analysis), image list, input hashes |
| `E2_E6/common/` | shared runner (`run_job.sh`, `run_calls.py`, `core.py`), prompt builder (`prep_lib.py`), bootstrap (`stats.py`) |

The `_dornfix` folders hold the analysis with the corrected human labels (`labels_dorn_corrected/`), which is the analysis reported in the paper. The `_dornfix_original` folders repeat it with the original labels; `analysis_dornfix_original/identity_check.log` checks that every value equals `analysis/` and `analysis_lenient/`.

## Rerun

From the package root (CPU):

```bash
bash E2_E6/E2/runs/20261216_main/code/analyze_job.sh          # analysis/, analysis_lenient/; prints ANALYZE_JOB_OK
bash E2_E6/E2/runs/20261216_main/code/dornfix/analyze_job.sh  # four _dornfix folders; prints ANALYZE_JOB_OK
python3 E2_E6/E2/runs/20261216_main/code/e2_independent_check.py
```

Model calls (GPU), one job per model (`qwen`, `gemma4`, `qwen3`, `gemma`, `internvl3_5`): `bash E2_E6/common/run_job.sh <model> E2_E6/E2/runs/20261216_main/calls/e2_calls.jsonl E2_E6/E2/runs/20261216_main/raw`; finished calls are skipped, so the same command resumes, and it ends with `JOB_EXIT ... rc=0`. The image calls and `code/label_audit_job.sh <model>` need the rendered images listed in `images.csv`, which are not shipped because they show benchmark code.

## Notes

- The run-time label search can miss the first label when the tokenizer merges it with the preceding text, so `audit/` rebuilds the image-call inputs on CPU.
- The placement-pilot records and equivalence-check calls cited in protocol.md §3 and §7 are not included; `code/e2_placement_pilot.py` is the pilot script.
