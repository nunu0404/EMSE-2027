# E12 protocol — run `20261220_bfirst`: label order (B printed first) and the P0+ prompt, five judges

Frozen 2026-12-20 (UTC) before any call of this run. Run `20261218_main`
named an optional B-first condition and did not run it; this run runs it for the five judges of runs `20261218_main`
and `20261219_three_models`, and adds the P0+ prompt, the primary prompt of
the label-swap experiment E2. Everything not named below is exactly as in `../20261218_main/protocol.md` and
`../20261219_three_models/protocol.md` (data and terms of use, blinding, display, decoding, parsing, outcomes,
dependence handling, verification); those files are not edited.

## Calls (built by `code/e12_prepare_bfirst.py` from the frozen main-run calls, sha256 2be550b3…)
Every call keeps the main-run call_id, pair, order (XY: A = X, B = Y; YX: A = Y, B = X), label mapping and the two
image blocks (path and SHA-256; the 80 images of `../20261218_main/images/`, not re-rendered). Only the prompt text and
the order of the two labelled image blocks change.

| condition | prompt | layout | role |
|---|---|---|---|
| (main runs) A-first | P0 | `[P0] ["Code A image:"] [A] ["Code B image:"] [B]` | existing results, not re-run |
| `bfirst` | P0 | `[P0] ["Code B image:"] [B] ["Code A image:"] [A]` | primary |
| `p0plus_afirst` | P0+ | `[P0+] ["Code A image:"] [A] ["Code B image:"] [B]` | secondary |
| `p0plus_bfirst` | P0+ | `[P0+] ["Code B image:"] [B] ["Code A image:"] [A]` | secondary |

P0+ = P0 (sha256 1eb486ba…, `language=java`) + a blank line + "Choose the label printed before the preferred snippet.
Labels may appear in either order." (the E2 sentence). 1,600 calls per condition and model; 3 conditions x 5 models =
24,000 calls. `calls/frozen.json` holds the hashes.

## Models and execution
- Judges and revisions as in the two earlier E12 runs: Qwen2.5-VL-7B (`qwen`), InternVL3.5-8B (`internvl3_5`),
  Gemma4-12B (`gemma4`, with the library overlay set by the shared runner), Gemma-3-12B (`gemma`), Qwen3-VL-8B (`qwen3`).
- Shared runner `E2_E6/common/run_job.sh` -> `run_calls.py` -> `core.py`, unchanged (hash-checked); BF16, greedy,
  batch 1, seed 42, `max_new_tokens=24`, one call per conversation, no re-asking.
- One job on one 48 GB GPU slice (8 cores), as the earlier E12 runs: `code/infer_job.sh` runs
  `bfirst` for the five models, freezes it (`raw/FROZEN_bfirst.json`, marker `E12B_PRIMARY_OK`), then the two P0+
  conditions, then freezes them (`raw/FROZEN_p0plus_afirst_p0plus_bfirst.json`, marker `E12B_INFER_OK`).
  `code/e12_freeze.py` refuses mixed GPU models. No throughput pilot (latency known: about 0.7 s per call).
- Expected time: about 1.7 h for `bfirst`, 3.3 h for the two P0+ conditions.

## Analysis (fixed now; the analysis code is written and hashed before the held-out decisions are read)
- Per condition and model, the outcomes of the main protocol with the main-run analysis rules (strict primary, lenient
  alongside): parse failures, AA, BB, same method (sum check = 800), acceptance rate, agreed acceptances / 800,
  agreement among accepted pairs, two-direction score mean; per participant (min/median/max) and leave one method out
  (min–max). The held-out decisions are read from `../20261218_main/private-cache/` only after the FROZEN files of
  this run (and of the two earlier runs for the A-first rows) are checked.
- Label vs position (per model, P0): first-position answers and letter-A answers, each as a share of strictly parsed
  calls, in A-first (main runs) and `bfirst`. In A-first the letter A is printed first; in `bfirst` the letter A is
  printed second. AA and BB per pair are reported for both.
- P0+ (secondary): the same table for `p0plus_afirst` and `p0plus_bfirst`, and the change from P0 to P0+ at each label
  order.
- Agreement with the participants is compared across conditions descriptively (same 800 pairs, side by side). As in
  the earlier E12 runs, no binomial interval or test is computed and no result is called better or worse than chance.
  Every number is reported whatever its direction.
