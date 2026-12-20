# E5 historical contrasts: Gemma4 on the six original RQ3 contrasts

This run replays the six content-vs-appearance contrasts of the original RQ3 run with Gemma4 (google/gemma-4-12B-it, revision pinned in `protocol.md`, BF16, greedy decoding, seed 42). The inputs are the 1,800 contrasts of `original_archive/data/rq3_variants/rq3_contrast_manifest.csv` (300 bases x 6 contrasts), each asked in both image orders with the unmodified P0 prompt, for 3,600 calls; contrast type and target are not part of the call. Each contrast is scored as target-consistent, other-consistent, order-discordant or parse failure, with a bootstrap over bases (seed 20261216, 10,000 replicates). The protocol in `protocol.md` was frozen before the first call and has no amendments.

## Files

| Path | Content |
|---|---|
| `protocol.md` | Frozen protocol |
| `code/e5h_prepare.py` | Builds the calls file and checks every image against its recorded sha256 |
| `code/e5h_analyze.py` | Scores the raw outputs and writes `analysis/` |
| `calls/e5h_calls.jsonl`, `calls/frozen.json` | The 3,600 calls; hashes of the calls file, prompt and input manifests |
| `raw/` | Raw model outputs and run manifest |
| `analysis/` | `summary.csv`, `pair_level.csv`, `exclusions.csv`, `validation.log` |
| `logs/` | Run log of the model calls; `memtest/` holds a 16-call memory test |

## Rerun

Analysis (CPU, from the package root):

```bash
python3 E2_E6/E5/runs/20261217_gemma4_historical/code/e5h_analyze.py
```

The script prints the contents of `analysis/validation.log`; the first line reads `calls 3600; duplicates 0; missing 0; unexpected 0`.

Model calls (GPU, resumable; finished call ids are skipped):

```bash
python3 E2_E6/E5/runs/20261217_gemma4_historical/code/e5h_prepare.py
bash E2_E6/common/run_job.sh gemma4 E2_E6/E5/runs/20261217_gemma4_historical/calls/e5h_calls.jsonl E2_E6/E5/runs/20261217_gemma4_historical/raw
```

Both steps need the rendered RQ3 variant images and their render metadata, which are not shipped because the images show benchmark code. The rebuilt calls file has the `calls_sha256` recorded in `calls/frozen.json`; a complete run ends with `RUN_DONE ... written=3600` and `JOB_EXIT ... rc=0`.

## Notes

- The "trash" variants corrupt the code and the "ugly" variants degrade the display, so code and appearance are confounded by construction; the results are a historical contrast only, are not pooled with `E2_E6/E5/runs/20261216_main/`, and enter no test.
- The calls ran on a 24 GB GPU memory slice, while the E5 main run used 48 GB slices, and outputs can differ slightly between slice sizes; `e5h_analyze.py` compares the `golden vs ugly_gold` outputs with the same image pairs of the main-run `composite` factor and writes the agreement to `validation.log`.
- `E2_E6/E5/runs/20261217_historical_other_models/` runs the same calls file with five models on 48 GB slices.
