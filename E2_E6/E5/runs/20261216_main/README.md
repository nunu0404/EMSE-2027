# E5: display-only changes to the same code

E5 tests whether a judge consistently prefers one display of the same source code when only the rendering changes. The 300 sources in `E2_E6/E5/jobs.csv` (100 each in Java, Python and CUDA) are shown under 7 factors (theme, font size, wrap width, indentation removed, blank lines removed, Gaussian blur sigma 4, and the composite golden to ugly_gold contrast) in both orders. That gives 4,200 calls per model, with the unmodified P0 prompt and greedy decoding. `protocol.md` fixes the design before the first call, with Qwen2.5-VL-7B and Gemma-4-12B as the pre-specified judges. Its Addendum A adds Qwen3-VL-8B and InternVL3.5-8B on a 24 GB GPU slice. Its Addendum B reruns them and adds Gemma-3-12B on 48 GB slices, the device used for the primary pair. Both extensions are outside the pre-specified Holm family.

## Files

| Path | Content |
|---|---|
| `protocol.md` | Frozen design, Addenda A and B |
| `E2_E6/E5/jobs.csv`, `E2_E6/E5/inputs.sha256` | Shared sample (source, factor, order, image paths) and image hashes |
| `calls/` | Frozen calls file `e5_calls.jsonl`; hashes in `frozen.json` |
| `audit/` | Identical-display audit: file and pixel equality, each model's preprocessed images |
| `raw/`, `raw_ext48gb/`, `raw_ext24gb/` | One JSON line per call, plus manifests: primary pair, extension on 48 GB, extension on 24 GB |
| `analysis/`, `analysis_ext48gb/`, `analysis_ext24gb/` | Strict parser (primary): `pair_level.csv`, `summary.csv`, `exclusions.csv`, `figure_data.csv`, `tables.tex`, `validation.log` |
| `analysis*_lenient/` | Same outputs with the lenient parser |
| `report/independent_check*.log` | Category counts recomputed from raw files with separate code |
| `code/` | `e5_prepare.py` (calls), `e5_audit.py`, `e5_analyze.py`, `e5_independent_check.py`, job wrappers |
| `logs/ext24gb_slice1.log` | Run log of the 24 GB extension |

## Rerun

Analysis (CPU; reads the shipped raw files and audit CSVs), from the package root:

```bash
bash E2_E6/E5/runs/20261216_main/code/analyze_job.sh       # prints ANALYZE_JOB_OK
bash E2_E6/E5/runs/20261216_main/code/analyze_ext_job.sh   # 24 GB extension; prints ANALYZE_EXT_JOB_OK
bash E2_E6/E5/runs/20261217_historical_other_models/code/analyze_job.sh   # 48 GB extension; prints ANALYZE_EXT48_OK
python3 E2_E6/E5/runs/20261216_main/code/e5_independent_check.py          # also: ext, ext48; last line reports max count deviation 0
```

Model calls (GPU) need the rendered images, which are not shipped because they show benchmark code. To rerun them, use `bash E2_E6/common/run_job.sh <qwen|gemma4> E2_E6/E5/runs/20261216_main/calls/e5_calls.jsonl E2_E6/E5/runs/20261216_main/raw`. It skips finished calls and ends with `RUN_DONE` and `JOB_EXIT ... rc=0`. For the extension, use `code/ext48_job.sh`. The audit (`code/audit_job.sh`, `code/audit_ext_job.sh`) also needs the images.

## Notes

- The reported extension results come from `raw_ext48gb/`. The 24 GB results are a device replication.
- The 48 GB extension analysis is run by the job script of the sibling run `20261217_historical_other_models`, which also runs that run's own analysis.
- `analysis/replay_check_qwen_composite.json` compares the Qwen composite counts with the original archive file `original_archive/results/rq3_content_vs_appearance/raw_inference/raw/Qwen__Qwen2.5-VL-7B-Instruct__image_only__promptB__seed42__full_20260721.jsonl`.
