# E13 pilot, 2026-12-19 09:31–09:33 UTC (Slurm jobs 671 / 672 / 673; 240 calls per model)
Technical results only. Pilot accuracies were not looked at and are not used for any decision; the analysis was run once
on the pilot data only as a pipeline check (`pilot/analysis/`, E13_ANALYZE_OK).

| | Opus 5.5 | Haiku 5.5 | GPT-6.2 Sol |
|---|---|---|---|
| responses / rejected requests / retries | 240 / 0 / 0 | 240 / 0 / 0 | 240 / 0 / 0 |
| answering model | claude-opus-5-5 (all) | claude-haiku-5-5 (all) | gpt-6.2-sol (all) |
| refusals | 7 (all on pair rq1_4223, CUDA; category `cyber`; 7 of its 12 calls) | 0 | 0 |
| truncated | 0 | 0 | 0 |
| strict-valid outputs | 199 (83 %) | 114 (48 %) | 240 (100 %) |
| lenient-valid outputs | 233 (all non-refusals) | 240 | 240 |
| strict-invalid but lenient-valid | 34; all are an explanation followed by an exact last line `FINAL_VERDICT: X`; mostly in the source condition | 126; all the same pattern; mostly in the image conditions except blur4 | 0 |
| output tokens median (image / source) | 14 / 132 | ~205 / 143 | 9 / 9 |
| thinking / reasoning tokens median (max) | 0 (209) | 0 in base/labelswap/repeat/wrap60, ~125 in source and blur4 (401) | 0 (0) |
| input tokens median (image / source) | 1,436 / 772 | 1,436 / 772 | 1,272 / 428 |
| list-price cost (240 calls) | 1.68 USD | 0.06 USD | 0.65 USD |
| latency median (p95) | 1.2 s (2.7) | 1.7 s (2.8) | 1.1 s (1.7) |

- `detail: "high"` was accepted for gpt-6.2-sol, and effort `low` was accepted by all three; no amendment needed for the
  request shapes.
- GPT-6.2 Sol used no reasoning tokens at effort `low`. Opus 5.5 thought in only a few calls. This is reported as
  observed.
- Extrapolation to the main run (10,596 calls per model, list price): Opus about 74 USD, Haiku about 2.7 USD, Sol about
  28.5 USD (total about 105 USD). About 160 calls/min per model at concurrency 4 (about 1 h per model; the three run in
  parallel).
- Format: the strict parser rejects every explanation-then-verdict answer. For Haiku (52 % of outputs) and for Opus in
  the source condition, the strict S would mainly measure compliance with "Return exactly one line" rather than order
  consistency. Whether to make the archived lenient parser primary for E13 is left to the authors, decided before
  the main run, on these format counts only.
