# E13 — three API models on the core manipulations (frozen 2026-12-19, before any API call)

## Why
The two most detailed experiments use the two least order-consistent open judges; do the conclusions hold for a more
consistent model? The open-model results stay the main results. E13 asks whether
the central effects also appear in current commercial models, on the same pairs, prompts and images. It is reported
as a separate robustness section; it does not replace or re-weight any open-model result. Chosen by the authors
on 2026-12-19: Claude Opus 5.5 + Claude Haiku 5.5 + GPT-6.2 Sol, standard (non-batch) API.

## Models (no substitution)
| key | provider | model id requested | list price USD / 1M in, out |
|---|---|---|---|
| opus55 | Anthropic Messages API | `claude-opus-5-5` | 4.00, 20.00 |
| haiku55 | Anthropic Messages API | `claude-haiku-5-5` | 0.10, 0.50 (prompt ≤ 100K) |
| sol62 | OpenAI Responses API | `gpt-6.2-sol` | 2.00, 10.00 |

- No server-side or client-side fallback model is configured. Anthropic's documentation recommends a fallback for
  Opus 5.5, but that would silently answer some calls with another model. A refusal is recorded as the model's answer
  (no verdict) and counted.
- The runner records the model id returned with every response and stops if it differs from the requested id (a
  dated variant of the same id is allowed and reported). OpenAI lists no dated snapshot for gpt-6.2-sol, so the
  provider can update the model behind the id; the run dates are reported.
- SDKs as installed in the miniconda environment, unchanged: `anthropic` 0.86.0, `openai` 2.37.0 (recorded per start in
  `*.manifest.jsonl`).

## Sample
The 883 E2/E3 pairs that remain after the Dorn-Java label correction (`labels_dorn_corrected/E2_scoring_ONLY.csv`;
Java 283, Python 300, CUDA 300; 500 distinct snippets). Every one of these pairs is also an RQ1 pair (8,809) and an RQ2
pair (2,938), so the same pairs have open-model results for E1/E2 and the E7 grid. Why 883 and not 8,809: cost (owner
decision). Precision check, done before freezing on existing open-model data with the same code
(`E13_frontier_api/planning/subsample_883/`): CIs at 883 pairs are about 2.0× (E1 contrasts) and 1.6× (flips) as wide
as at full size. Every full-size point estimate fell inside the 883-pair CI. Effects of about ≥ 8 pp (image − text) and
≥ 3 pp (flip differences) kept their conclusion, while smaller effects did not. E13 can therefore show large effects
and levels, but cannot show small ones. A CI that contains 0 is reported as "not detected at this sample size",
never as "no effect".

## Conditions (6 × both code orders = 12 calls per pair, 10,596 calls per model)
All content is copied from frozen call files of earlier experiments. No prompt text is written for E13.
| condition | content | source / identity check |
|---|---|---|
| base | P0, `Code A image:`, image, `Code B image:`, image (monokai_dark, fs20, wrap80) | E2 P0 run, route image, first label A; byte-identical to the E7 grid base call (checked for all 1,766) |
| source | E1 text template (P0 head, fenced code A and B, P0 output instruction) | E2 P0 run, route source, first label A (= E1 text prompt) |
| labelswap | as base, but the first-shown snippet carries the letter B | E2 P0 run, route image, first label B |
| blur4 | as base with Gaussian σ = 4 images | byte-identical to E7 grid call `c16__gaussian_sigma_4` (checked for all 1,766) |
| wrap60 | as base with wrap width 60 images | byte-identical to E7 grid call `c08__monokai_dark__fs20__wrap60__lnon` (all 1,766) |
| repeat | exact copy of base, sent as a separate request | measures run-to-run variation (API decoding is not greedy) |

Call file: `calls/e13_calls.jsonl`, sha256 in `calls/frozen.json`. The queue order is a seeded shuffle (seed 42), so
the six conditions are interleaved in time. All three models use the same queue.
Images: PNG bytes are sent unchanged (sha256-checked at send time). The largest image is 1028×1574 px (base/blur4)
or 788×1868 px (wrap60), i.e. at most 2,109 Claude image tokens. That is below Anthropic's limits (2,576 px edge,
4,784 tokens), so no image is resized by Anthropic. For OpenAI it is at most 1,650 patches of 32 px, below the
documented 30,000-patch limit.

## Settings (identical for the three models wherever the APIs allow)
- One single-turn user message per call, no system prompt or instructions, no tools, no prompt caching.
- Reasoning: on, at the lowest effort level that all three accept with reasoning on: `effort = low`.
  Anthropic: `thinking = {"type": "adaptive"}`, `output_config = {"effort": "low"}`. Thinking cannot be switched off
  on Opus 5.5, and the default effort would be `medium`. OpenAI: `reasoning = {"effort": "low"}`; gpt-6.2-sol rejects
  `none`.
- Output cap 16,000 tokens for all (includes thinking / reasoning tokens). A truncated answer is final and counts as
  no verdict.
- No temperature / top_p / top_k (Anthropic API rejects them for these models; OpenAI defaults left unchanged).
- OpenAI: `store = false`; image `detail = "high"`, as in the archived GPT runs. The OpenAI docs list
  low/high/original/auto but do not state which of them gpt-6.2-sol accepts. If the pilot shows `high` is rejected,
  an amendment is written before the main run.
- Differences from the open-model runs, accepted by design and reported: reasoning is on; decoding is the provider's
  default sampling, not greedy; no verdict logits, so no logit-based measures (D / average accuracy) for E13.

## Runner (`code/run_api.py`)
- Append-only JSONL per model (`raw/<key>.jsonl`, full response objects in `raw/<key>.responses.jsonl`). The run is
  resumable by call id.
- Any HTTP 200 response is final and never re-asked, whatever it contains: refusal, empty text, truncation or
  unparsable text.
- Only transport failures are retried (connection, timeout, 408/409/429/5xx/529), with exponential backoff, up to 10
  attempts. A call still failing is logged in `<key>.errors.jsonl` and tried again on the next start.
- The run stops on 401/403/404, on quota errors, and if the answering model differs from the requested model.
- Other 4xx answers are logged as `request_rejected`, are not retried, and count as no verdict. More than 10 of them
  stop the run.
- Spend cap per job (`--max-usd`, list price × returned usage): pilot 5 / 1 / 5 USD, main 140 / 5 / 70 USD for
  Opus / Haiku / Sol.
- One Slurm CPU job per model. Concurrency 6 requests per job, lowered only if rate limits require it.
  Concurrency does not change the content of any call.
- Keys are read from a mode-600 file created by the person who runs the experiment (`~/.config/e13_api/keys.env`). They are never printed or
  logged.

## Parsing
Strict parser (primary, as for the open models): the whole stripped output must be exactly `FINAL_VERDICT: A` or
`FINAL_VERDICT: B`. Lenient parser (sensitivity): the archived parser (last FINAL_VERDICT match, else a bare
letter). A letter is mapped to the snippet printed after that letter, never by position.

## Pilot (before the main run)
20 pairs (7 Java, 7 Python, 6 CUDA; seed 42; `calls/pilot_ids.txt`), all 12 calls per pair = 240 calls per model,
written to `pilot/raw/`. Purpose:
- technical acceptance of every request shape;
- response format (share of strict-valid outputs);
- token use and latency, to update the cost and time estimate.

Pilot calls are not pooled into the main results, and the main run sends all 10,596 calls anew. Settings can change
after the pilot only for a technical reason (a rejected request shape). Any such change is written as an amendment
before the main run. Pilot accuracies are not used to choose anything.

## Analysis (`code/e13_analyze.py`, tested on synthetic data and on the open-model data, see "Checks")
- Per condition × language, as in E1/E2:
  - S = share of pairs not accepted (both orders parsed and the same snippet chosen; a missing or unparsable verdict
    counts as not accepted)
  - parse-failure share, discordance
  - conditional accuracy K = correct accepted / accepted
  - yield E = correct accepted / pairs
  - gold = corrected human preference
- Image − source (base vs source): dS (primary), dE, dK.
- Position and label effect (E2 definitions and cells, from base + labelswap, image route only, complete cases;
  worst/best bounds alongside).
- Fixed-order flip rates (E7 definition: presentations parsed in both conditions):
  - base → blur4, base → wrap60, base → repeat
  - excess flip = flip(blur4 or wrap60) − flip(repeat)
- Intervals:
  - snippet-cluster bootstrap (`E2_E6/common/stats.py`: `pair_weights`, seed 20261216, 10,000 replicates, one
    weight matrix per language shared by all estimands of a model), 95 % percentile
  - language summary = equal-weight mean of Java, Python and CUDA
- Holm within each model over 5 primary tests (strict parser, equal-weight mean):
  - dS image − source
  - position effect
  - label effect
  - excess flip blur4
  - excess flip wrap60

  Everything else is descriptive. The lenient parser gives a sensitivity table.
- Open models, descriptive, same code on the same 883 pairs:
  - base/source/labelswap from the E2 P0 run
  - base/blur4/wrap60 from the E7 five-model grid run
  - "repeat" = E2 base vs E7 grid base, i.e. the same call in two runs (open models decode greedily)

  Models whose grid is not complete are shown without flip rows.
- Usage, cost (list price), latency, refusals, truncations and parse failures are reported per model and condition.
- All results are reported, including null and contrary ones.

## Checks done before freezing (offline, no API call)
- `code/make_calls.py`: identity checks above, image hashes, label/image order per call (MAKE_CALLS_OK).
- `code/test_e13.py`:
  - parsers
  - request shapes (no sampling params, no system prompt, no fallbacks, effort low, store false)
  - runner resume, retry, budget stop and model-substitution stop with an offline mock
  - analysis on synthetic data with known values, including missing calls and strict/lenient differences
  - result: E13_TESTS_OK
- Analysis on the open models (`tests/open_check/`, 300 replicates):
  - position/label effects and the S/E/K/parse-failure/discordance levels reproduce the E2 corrected summaries
    exactly (280 values, max |diff| 1.4e-14)
  - flip rates of Qwen2.5-VL and Gemma4 match an independent recomputation exactly

## Data sent to the providers
Rendered images and the source text of public benchmark snippets, plus P0. The original runs already sent the same kind of
content to OpenAI. No personal data. No E12 material.

## Amendment 1 (2026-12-19T09:37Z, after the pilot, before any main-run call) — primary parser
Decided by the authors on the pilot's format counts only (`pilot/PILOT_REPORT.md`; pilot accuracies were not
looked at). In the pilot, 34 Opus 5.5 outputs and 126 Haiku 5.5 outputs (52 %) gave a short explanation followed by an
exact last line `FINAL_VERDICT: A/B`. All lenient-valid outputs had this form; the rest were refusals. Under the strict
parser these count as no verdict, so for these models S would mainly measure compliance with "Return exactly one
line" rather than order consistency.
- Primary parser for E13 = the lenient (archived) parser, as already used for the archived GPT checks and the E7 flips.
  The Holm family of 5 primary tests is applied to the lenient results.
- Strict-parser results are computed and reported in full alongside, as format compliance / sensitivity. This
  applies to the open-model comparison rows too.
- Nothing else changes: calls, settings, runner, estimands, bootstrap. Code: `PRIMARY_PARSER = "lenient"` in
  `code/e13_analyze.py`; tests rerun (E13_TESTS_OK). Hashes after this amendment: `AMENDMENT1_SHA256SUMS`.
- Pilot observations also reported, with no change: the Opus refusals (category `cyber`, all on one CUDA pair) count as
  no verdict, and no fallback model is used. Main-run spend caps unchanged (140 / 5 / 70 USD).
