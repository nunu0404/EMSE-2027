# E13: three API models on the core manipulations

E13 tests whether the central effects measured with the open models also appear in three commercial models called through their APIs: Claude Opus 5.5 (`claude-opus-5-5`), Claude Haiku 5.5 (`claude-haiku-5-5`) and GPT-6.2 Sol (`gpt-6.2-sol`). The sample is the 883 E2/E3 pairs under the corrected labels (`labels_dorn_corrected/E2_scoring_ONLY.csv`; Java 283, Python 300, CUDA 300). Each pair is sent in six conditions (base, source text, label swap, Gaussian blur σ = 4, wrap width 60, repeat of base) and in both code orders. That gives 12 calls per pair and 10,596 calls per model, with all content copied from the frozen E2 and E7 call files. `protocol.md` was frozen before any API call (hashes in `FROZEN_SHA256SUMS`). Its Amendment 1 was written after the 20-pair pilot and before the main run. It makes the lenient parser primary and reports the strict parser alongside (hashes in `AMENDMENT1_SHA256SUMS`).

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen protocol with Amendment 1 |
| `calls/` | frozen call file `e13_calls.jsonl` (images by path and sha256), `frozen.json`, `pilot_ids.txt` |
| `code/make_calls.py` | builds the call file |
| `code/run_api.py`, `code/e13_lib.py` | API runner; request builders and parsers |
| `code/e13_analyze.py` | estimates and snippet-cluster bootstrap intervals for the three API models and the five open models on the same pairs |
| `code/e13_independent_check.py` | recomputes the point estimates from `raw/` with separate code |
| `code/e13_tables.py` | writes `report/tables.tex`, `report/key_numbers.csv`, `report/figure_data.csv` |
| `code/test_e13.py` | offline tests on mock and synthetic data |
| `code/*_job.sh`, `setup/set_keys.sh` | wrappers for analysis and API runs; key entry |
| `raw/`, `pilot/raw/` | answers per model: `<model>.jsonl` (parsed), `.responses.jsonl` (full responses), `.manifest.jsonl` (settings, SDK versions, start times) |
| `analysis/`, `pilot/analysis/` | `estimates.csv`, `summary.txt`, `validation.json` |
| `analysis_check/independent_check.log` | output of the independent check |
| `pilot/PILOT_REPORT.md` | pilot response formats, refusals and token use |

## Rerun

From the package root (CPU only, no API calls):

```
bash E13_frontier_api/runs/20261219_api3/code/analyze_job.sh all            # prints E13_ANALYZE_JOB_OK
python3 E13_frontier_api/runs/20261219_api3/code/e13_independent_check.py   # prints E13_INDEPENDENT_OK
python3 E13_frontier_api/runs/20261219_api3/code/e13_tables.py              # prints E13_TABLES_OK
```

`analyze_job.sh all` reads the open-model answers from the E2 P0 run and the E7 five-judge grid. `analyze_job.sh pilot` repeats the pilot analysis.

New API calls require the rendered images named in the call file. These images are not shipped because they show benchmark code. `setup/set_keys.sh` asks for the provider keys with hidden input and stores them in a mode-600 file without printing them. `code/run_job.sh <opus55|haiku55|sol62> <pilot|all> <concurrency> <max_usd>` then sends the calls. The runner appends to `raw/` and skips calls that are already answered there, so move the shipped `raw/` aside before collecting new answers.

## Notes

- Unlike the open-model runs, the API models reason (effort `low`) and use the provider's default sampling. They return no verdict logits, so no logit-based measures are computed.
- `gpt-6.2-sol` has no dated snapshot, so the model behind this id can change. The run dates are in the manifests.
- Refusals and truncated answers count as no verdict.
