# E7b: Qwen3-VL-8B full rendering grid on 24 GB GPUs

This folder holds the Qwen3-VL-8B part of the five-model RQ2 grid. Qwen/Qwen3-VL-8B-Instruct judged the 17 frozen condition files of `../20261217_main/calls/` (12 rendering conditions, two layout removals, three blur levels). Each file has 3,000 pairs in both orders, so the run makes 6,000 calls per condition and 102,000 calls in total. `protocol.md` fixes the setup: everything matches `../20261217_other_models/protocol.md` (runner, environment, BF16 greedy decoding, seed 42) except the device, which is two 24 GB GPUs. Addendum 3 of that protocol states that GPU size is not a factor of the experiment.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen setup of this run |
| `code/worker24.sh` | one worker per GPU. It takes the next unclaimed condition from `../20261217_main/calls/queue.txt` and runs the whole condition through `E2_E6/common/run_job.sh` |
| `raw/` | `qwen3__<condition>.jsonl` (one line per call), `.manifest.json` (model, revision, call-file hash), `done__*.jsonl` (empty marker for each finished condition) |
| `logs/` | `worker_slice0.log` and `worker_slice1.log` (device and runner output), `frozen_before_run.sha256` (hashes of the protocol and the worker, taken before the first call) |

The analysis of all five models is in `../20261217_other_models/`, which reads `raw/` from this folder.

## Rerun

Run this from the package root (CPU only). It writes `../20261217_other_models/analysis_dornfix/`, which uses the corrected human labels, and prints `E7B_DORNFIX_JOB_OK`:

```bash
bash E7_rq2_fullgrid_gemma4/runs/20261217_other_models/code/dornfix/analyze_job_dornfix.sh corrected qwen gemma4 internvl3_5 gemma qwen3
```

The model calls (GPU) need the rendered images named in the call files. These images are not shipped because they show benchmark code. Start one worker per GPU:

```bash
mkdir -p E7_rq2_fullgrid_gemma4/runs/20261219_qwen3_24gb/claims
bash E7_rq2_fullgrid_gemma4/runs/20261219_qwen3_24gb/code/worker24.sh <cuda-device>
```

## Notes

- The worker skips any condition that has a `done__` marker, and the runner resumes from calls already in `raw/`. Move `raw/` aside before a fresh run.
