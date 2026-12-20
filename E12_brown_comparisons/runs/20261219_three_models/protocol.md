# E12 protocol — run `20261219_three_models`: Gemma4-12B, Gemma-3-12B and Qwen3-VL-8B on the same calls

Frozen 2026-12-19 (UTC) before any call of this run, so that the external check uses the same five judges as the
other analyses. This run repeats run `20261218_main`
(Qwen2.5-VL-7B, InternVL3.5-8B) for three more models; the model is the **only** change. Everything not named
below is exactly as in `../20261218_main/protocol.md` (data and terms of use, blinding, display, prompt, layout,
orders, decoding, parsing, outcomes, dependence handling, verification); that file is not edited.

## Identical to run 20261218_main
- Calls: `calls/e12_calls.jsonl` is a byte copy of `../20261218_main/calls/e12_calls.jsonl`
  (sha256 2be550b3…, 1,600 calls = 800 pairs x orders XY and YX; `calls/frozen.json` copied as well). The calls
  read the 80 images of `../20261218_main/images/` by absolute path and check each image's SHA-256 before use; no
  image is re-rendered.
- Prompt P0 (sha256 1eb486ba…, `language=java`), layout `[P0] ["Code A image:"] [A] ["Code B image:"] [B]`, BF16,
  greedy, batch 1, seed 42, `max_new_tokens=24`, one call per conversation, no re-asking; the shared runner
  `E2_E6/common/run_job.sh` -> `run_calls.py` -> `core.py` (hash-pinned E1 runner and original RQ1 adapters),
  unchanged.
- One job on one 48 GB GPU slice, 8 CPU cores, all models of this run in the same job; throughput pilot =
  first 40 calls per model (`LIMIT=40`), which are the first calls of the main run; `e12_freeze.py` checks
  completeness, the calls hash and one GPU model across sessions, and writes `raw/FROZEN.json` before anything
  reads the held-out decisions.
- Code: `code/e12_freeze.py` and `code/e12_throughput.py` are copies with the model list as the only change
  (`code/diff_vs_20261218_main.txt`); `code/infer_job.sh` follows the main run's job script with the model list
  changed and a check of `logs/frozen_before_run.sha256` added.

## What changes
| key | model | revision |
|---|---|---|
| `gemma4` | google/gemma-4-12B-it | 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 |
| `gemma` | google/gemma-3-12b-it | 96b6f1eccf38110c56df3a15bffe176da04bfd80 |
| `qwen3` | Qwen/Qwen3-VL-8B-Instruct | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b |

These are the revisions pinned in the E1 runner and used for the same models in E1 and E7. Gemma4 runs with
the library overlay `E1_text_vs_image/env/gemma4_tf5161`, set by the shared runner as in all its Gemma4 jobs.

## Execution
Expected inference time: about 1–1.5 h (main run: 52 min for two models).

## Analysis (fixed now, run after `raw/FROZEN.json` exists)
- The outcomes of section "Outcomes" of the main protocol, per model, strict parser primary and lenient alongside:
  parse failures, AA, BB, same method (sum check = 800), acceptance rate, agreed acceptances / 800, agreement among
  accepted pairs, two-direction score mean (agreement among pairs with m != 0, ties and unavailable shown, and
  agreements / 800); per participant (20 rows, min/median/max); leave one method out (80 recomputations, min–max).
- The analysis and independent-check scripts of the main run are used with the model list and the raw folder of
  each model as the only changes; the held-out decisions are read from the main run's `private-cache/`, after the
  check of this run's `raw/FROZEN.json` (and of the main run's, for the two earlier models).
- A five-model table joins the unchanged results of the main run (Qwen2.5-VL-7B, InternVL3.5-8B) with the three
  models of this run. No binomial interval or test; no result is called better or worse than chance (unchanged
  rule). Every number is reported whatever its direction.
