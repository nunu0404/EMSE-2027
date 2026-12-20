# E5 blur levels: Gaussian blur sigma 1 and sigma 2

This run extends E5 to two milder blur levels. Each judge compares the original rendering of a source with a copy blurred at sigma 1 or sigma 2. The design matches the E5 main run (`../20261216_main/`): the same 300 sources (100 each of Java, Python and CUDA), the same rendering, prompt P0 and decoding, both presentation orders, and two judges (Qwen2.5-VL-7B, Gemma4-12B). That gives 300 x 2 levels x 2 orders x 2 models = 2,400 calls. The analysis reads the main run's 1,200 sigma-4 calls but does not rerun them. `protocol.md` was frozen before the first call and has no amendments. The run is post hoc and sits outside the main run's Holm family.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen design, metrics and bootstrap settings |
| `calls/e5b_calls.jsonl`, `calls/frozen.json` | 1,200 calls (sent to each model) and the hashes of calls, prompt, images and `E2_E6/E5/jobs.csv` |
| `raw/<model>__e5b_calls.jsonl`, `raw/<model>__e5b_calls.manifest.json` | one line per call (response, choice, latency) and the model revision and environment |
| `analysis/`, `analysis_lenient/` | strict-parser (primary) and lenient-parser outputs: `summary.csv`, `level_differences.csv`, `pair_level.csv`, `exclusions.csv`, `figure_data.csv` with `figure_data_README.txt`, `validation.log` |
| `report/table_blur_levels.tex` | LaTeX table generated from `analysis/summary.csv` |
| `report/independent_check.log` | separate recount from the runner's recorded choices, compared with `summary.csv` |
| `code/` | `e5b_prepare.py` (builds the calls file), `e5b_analyze.py`, `analyze_job.sh`, `e5b_independent_check.py` |

## Rerun

From the package root (CPU only; this also reads `E2_E6/E5/runs/20261216_main/raw/`):

```bash
bash E2_E6/E5/runs/20261217_blur12/code/analyze_job.sh                    # prints E5B_JOB_OK
python3 E2_E6/E5/runs/20261217_blur12/code/e5b_independent_check.py       # prints INDEPENDENT_CHECK_OK
```

Model calls (GPU), one per model (`qwen`, `gemma4`). Finished calls are skipped:

```bash
bash E2_E6/common/run_job.sh qwen E2_E6/E5/runs/20261217_blur12/calls/e5b_calls.jsonl E2_E6/E5/runs/20261217_blur12/raw
```

These calls and `e5b_prepare.py` need the rendered images and their render metadata. The package does not ship them because they show benchmark code.

## Notes

- Responses with no verdict count as parse failures and were not re-asked, as the protocol requires. Many Gemma4 responses say the two images are identical and stop at the 24-token limit.
