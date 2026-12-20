# Qwen3-VL-8B full RQ2 grid on two 24 GB GPU slices (written 2026-12-19 before any call of this run)
- Why: the 48 GB slices were taken by the Gemma-3 and InternVL3.5 grids (`../20261217_other_models`); this run uses two
  idle 24 GB slices of the same GPU type meanwhile.
- Identical to `../20261217_other_models/protocol.md` except the device: the 17 frozen call files of
  `../20261217_main/calls/` (hashes in its `frozen.json`), shared runner `E2_E6/common/run_calls.py`, same environment,
  Qwen/Qwen3-VL-8B-Instruct at the pinned revision, BF16, greedy, batch 1, seed 42, max_new_tokens 24, P0 unchanged,
  no retry. Device: two 24 GB slices (MIG 1g.24gb) of one NVIDIA RTX PRO 6000 Blackwell; each worker takes the next unclaimed
  condition (`code/worker24.sh`), so every condition runs whole on one slice; both slices are the same size.
- A 48 GB run of Qwen3-VL-8B stays planned. Which Qwen3-VL run enters the five-model table is decided before any table:
  (a) the 48 GB run, as for the other four models (this run is then a cross-device check, like the 24 GB Gemma4 run), or
  (b) this run, reported with its device. Until then neither is used in a table.
- Analysis: the same scripts as `../20261217_other_models` (Addendum 2), unchanged.

## Decision (2026-12-19 05:50 UTC): option (b)
GPU slice size is not a factor of this experiment: this run is the Qwen3-VL-8B grid of the five-model table, reported
with its device. The 48 GB run was not started.
See `../20261217_other_models/protocol.md` Addendum 3.
