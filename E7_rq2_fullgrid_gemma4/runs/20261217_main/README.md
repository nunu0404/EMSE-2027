# E7 Gemma4-12B on the full RQ2 rendering grid (24 GB run)

This run gives Gemma4-12B (google/gemma-4-12B-it, BF16, greedy decoding, seed 42) the full RQ2 rendering grid: 12 grid conditions (3 themes x 2 font sizes x 2 wrap widths) and 5 perturbations (no indentation, no blank lines, Gaussian blur sigma 1, 2, 4). Each condition uses the same 3,000 pairs (1,000 per language) in both orders with the unmodified P0 prompt, which gives 102,000 calls. The run used a 24 GB GPU slice and is a cross-device check of the 48 GB Gemma4 grid in `../20261217_other_models/raw_gemma4/`. The folder also holds the flip analysis of the archived two-model full grid (Qwen2.5-VL-7B, InternVL3-8B). The design is frozen in `protocol.md`, and its Addendum 1 defines the flip analysis before any flip rate was computed.

## Files

| Path | Content |
|---|---|
| `protocol.md` | Frozen protocol and Addendum 1 (flip analysis) |
| `calls/` | One frozen calls file per condition (`c00` to `c16`), `frozen.json` (hashes, queue order), `queue.txt`, gate and memory-test calls |
| `raw/` | Model outputs per condition (`gemma4__<file>.jsonl` with manifest). Empty `done__<file>.jsonl` files mark finished conditions |
| `gate/` | 200 baseline calls run before the main run, and their agreement with the archived Gemma4 calls (`gate_vs_archive.json`) |
| `memtest/` | 30 calls with the largest images, run to check GPU memory |
| `logs/` | Worker and gate logs |
| `analysis/flips_archive/` | Flip rates by kind of rendering change for the archived grid: `flips_by_group.csv`, `flips_vs_theme.csv`, `validation.log` |
| `code/` | `e7_prepare.py` (writes `calls/`), `worker.sh` (runs the queue), `e7_flips.py` and `flips_job.sh` (flip analysis) |

## Rerun

Flip analysis of the archived grid (CPU, from the package root). It reads `original_archive/results/rq2_reliability/full_grid_2models/A_B_PAIR_LEVEL.csv`:

```
bash E7_rq2_fullgrid_gemma4/runs/20261217_main/code/flips_job.sh E7_rq2_fullgrid_gemma4/runs/20261217_main/analysis/flips_archive --archive
```

On success the script prints `FLIPS_OK`, which is also the last line of `validation.log`, and then `FLIPS_JOB_END`.

Model calls (GPU): `python3 E7_rq2_fullgrid_gemma4/runs/20261217_main/code/e7_prepare.py` rebuilds and hashes the calls. `bash E7_rq2_fullgrid_gemma4/runs/20261217_main/code/worker.sh <gpu-index>` then runs the queue through `E2_E6/common/run_job.sh` and skips every condition that has a `done__` marker. Both steps need the rendered images and their render metadata. These are not shipped because the images show benchmark code.

## Notes

- The Gemma4 analysis in `../20261217_other_models/` uses the 48 GB run. The comparison of this run with that run is in `../20261217_other_models/analysis/validation.log`.
- The archived Gemma4 calls ran on a different device, so the gate compares verdicts, not logits.
- The flip analysis reads only model verdicts, not human ratings, so it has no corrected-label (`_dornfix`) variant.
