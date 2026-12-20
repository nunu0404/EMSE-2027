# RQ3 historical contrasts for the remaining three primary models (frozen 2026-12-17 before any call)
- Purpose: the same core model set in every RQ. The archived RQ3 has Qwen2.5-VL and InternVL3-8B;
  Gemma4 was added in `../20261217_gemma4_historical`. This run adds Qwen3-VL-8B, Gemma-3-12B and InternVL3.5-8B,
  so that all five RQ1 models have RQ3 results.
- Calls: the frozen file of the Gemma4 run, unchanged (`../20261217_gemma4_historical/calls/e5h_calls.jsonl`,
  sha 778208db…, 3,600 calls = 1,800 contrasts x 2 orders, unmodified P0, original image layout).
- Runner, decoding and parsing as in E5. Device: 48 GB Slurm slice (`--vram 40`) for all three models.
  (Gemma4 ran on a 24 GB slice; every contrast is within one model.)
- Analysis: `../20261217_gemma4_historical/code/e5h_analyze.py` logic, per model; counts of target-consistent,
  opposite-consistent, order-discordant, invalid. As the specification requires, these contrasts are reported only
  as historical contrasts in which code corruption is confounded with rendering.
- Post hoc addition.

## Addendum 1 (2026-12-17, before any call of this run) — one setup for all five models
For the same reason as in the grid run (nothing but the manipulated variable may differ within an experiment),
Gemma4-12B and Qwen2.5-VL-7B are run here as well: same calls file, same runner, 48 GB Slurm slice. The five-model
RQ3 table comes only from this folder. The earlier Gemma4 run on the 24 GB slice and the archived Qwen2.5-VL RQ3
calls serve as replication checks.
