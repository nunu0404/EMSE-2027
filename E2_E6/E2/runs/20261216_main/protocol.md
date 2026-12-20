# E2 protocol — first-position preference vs. A/B-label preference (image vs. source)

Frozen 2026-12-16 before any main-run call. Run id `20261216_main`.
Nothing outside `E2_E6/` is written.

## 1. Sample
- `../../jobs.csv` (sha256 dce17df5…82ae): 900 pairs = 3 languages × 3 rating-gap strata × 100 pairs; 504 unique snippets.
- For each pair, X = first snippet of `order=AB`, Y = the other one.
- 8 calls per pair: code order {XY, YX} × label placement {first item labelled A, first item labelled B} × route {image, source}. 7,200 calls per model.
- Images: `../../images.csv` (Monokai dark, 20 px, wrap 80, line numbers; the RQ1 main-run PNGs, pixels untouched, sha256 checked against `inputs.sha256` at every load).
- Source: `raw_code` by `rq0_id` from `data/snippets/snippets_552_with_human_ratings.csv`; no other column is read at inference time.
- `scoring_ONLY.csv` is opened only by `e2_analyze.py` (after inference) for the K/N-type accuracy columns. The primary contrasts do not use it.

## 2. Models
Default: `qwen` (Qwen/Qwen2.5-VL-7B-Instruct @ cc594898…) and `gemma4` (google/gemma-4-12B-it @ 707f0a3b…).
Extension, same design, if GPU time allows: `qwen3`, `gemma`, `internvl3_5` (36,000 calls for five models).
Loading, chat template, generation arguments and verdict-logit capture are those of the original RQ1 runners, imported read-only and hash-pinned through the E1 runner (`common/core.py`). BF16, greedy (`do_sample=False`), batch 1, seed 42, `max_new_tokens=24`, no truncation, thinking disabled for Gemma-4. Gemma-4 effective logits = BF16 `30·tanh(x/30)` applied once to the raw LM-head hook values.
All jobs: one 48 GB MIG slice, the same slice size for every model and route; the GPU actually received is logged.

## 3. Prompt (frozen; `calls/frozen.json`, examples in `calls/examples/`)
- P0 (`config/prompts/prompt_B_readability_judge.txt`, sha256 1eb486ba…) is kept verbatim, including the criteria and the final `FINAL_VERDICT: A / or / FINAL_VERDICT: B` example order. The mandated sentence
  “Choose the label printed before the preferred snippet. Labels may appear in either order.”
  is appended as a final paragraph.
- Image route, content blocks (same block structure as RQ1): `[P0+sentence] ["Code <L1> image:"] [image 1] ["Code <L2> image:"] [image 2]`.
- Source route, one text block: `P0+sentence`, blank line, `Code <L1>:` + fenced raw code, blank line, `Code <L2>:` + fenced raw code. Raw code verbatim; one trailing newline added only if absent; no language tag, no line numbers, no wrapping. No fence collisions exist in the 552 snippets.
- Differences from RQ1/E1 that must not be read as a label effect: the added sentence; in the source route the code follows the instruction (in E1 the code preceded the output instruction).

### Validity-only pilots that fixed the sentence placement (Gemma-4, 24 GB container slice; records in `pilots/`)
The first placement tried (own paragraph directly before “Return exactly one line:”) made Gemma-4 write explanations instead of a verdict: 140/144 invalid outputs (image 45/48; source 95/96 in two source layouts). A second pilot on 6 pairs compared three other placements, counting invalid outputs only:

| placement of the sentence | image invalid | source invalid |
|---|---|---|
| own paragraph after the first P0 paragraph | 16/24 | 18/24 |
| same paragraph as the first P0 sentence | 22/24 | 20/24 |
| final paragraph after the output example | 0/24 | 0/24 |

The last placement was frozen. The choice used the invalid-output count only; verdict direction was not examined and the scoring key was not opened. Pilot calls are not part of the analysis sample files (the main run recomputes all 7,200 calls with the frozen prompt). Consequence to report: Gemma-4's compliance with the one-line format depends on where an extra instruction sentence is placed.

## 4. Validity and exclusions
- Valid response: after stripping surrounding whitespace the output is exactly `FINAL_VERDICT: A` or `FINAL_VERDICT: B` (strict rule, primary). The original lenient regex parser (used for the archived RQ1 numbers) is stored as a sensitivity variant.
- Invalid responses are never regenerated. Only infrastructure errors (CUDA/OOM/NVML) are retried, up to 3 attempts, logged in `*.errors.jsonl`; calls still failing are “incomplete”, separate from invalid.
- Chosen snippet = the snippet whose printed label equals the returned letter (`first_label`/`second_label`), never the position.
- Every call records the decoded label order actually present in the model input, image-placeholder runs, the SHA-256 of the pixel tensor, input-token hash, raw output, verdict-token ids, raw and effective A/B logits, latency.

## 5. Outcomes
Let x(o, l) ∈ {0, 1} be “X chosen” in the cell with code order o ∈ {XY (X first), YX (X second)} and X's label l ∈ {A, B}.

Primary (per model, per route; pairs with all four cells of the route valid):
- Position effect  P = ½[(x(XY,A) − x(YX,A)) + (x(XY,B) − x(YX,B))]: X chosen more often when first (positive = first-position preference), in percentage points.
- Label effect  L = ½[(x(XY,A) − x(XY,B)) + (x(YX,A) − x(YX,B))]: X chosen more often when labelled A (positive = preference for label A, negative = preference for label B), in percentage points.
- Image − source for P and for L, on the pairs with all eight cells valid (common sample).

Secondary: per-cell first-choice rate, B-choice rate, invalid rate with valid denominators; chosen ids; number of pairs dropped from complete-case analyses; worst/best bounds for each contrast with every missing x set to 0 or 1 in the direction that minimises/maximises the contrast (all pairs in the denominator); order-swap acceptance with the label placement held fixed (two acceptance rates per route: first=A and first=B) with V/N, K/V, K/N and K/N+(1−V/N)/2 against `scoring_ONLY.csv`; logit-based version (mean over the two code orders of logit(X's label) − logit(Y's label)), ties and missing scores counted separately and never as correct.
The effect of the fixed A-then-B output example is not separable in this design.

## 6. Statistics
- Per language: resample whitespace-normalised source groups with replacement; pair weight = product of the draw counts of its two endpoints (a pair whose endpoints fall in the same group uses the count once). Same weights for all cells, routes and models within a replicate. Seed 20261216, 10,000 replicates, two-sided 95% percentile intervals. Per-language estimates and their equal-weight mean are reported.
- Tests: the image − source differences of P and of L per model form one family (2 × number of models); bootstrap two-sided p with Holm correction. Everything else is descriptive with intervals.
- Mock judges (always-first, always-B, always-X, always-label-A) must give (P, L) = (+100, 0), (0, −100), (0, 0), (0, +100) pp: `code/test_e2.py`.

## 7. Resources and order of work
- Equivalence check first (`common/equiv`, 120 calls per model): the generic content path must reproduce the E1 runner's records in the same slice size.
- Expected speed from E1 on the 48 GB slice: Qwen2.5 image ≈1.6 calls/s, text ≈4.4/s; Gemma-4 image ≈0.85/s, text ≈2.0/s → Qwen ≈0.9 GPU-h, Gemma-4 ≈1.7 GPU-h for 7,200 calls each. The first 300 calls of each job are the timing pilot.
- Checkpoint key: `call_id = pair|code order|labels|route` per model; finished keys are skipped; the calls file hash is pinned in the manifest.
- Resume: rerun the same `bash common/run_job.sh <model> calls/e2_calls.jsonl raw` command (README).
