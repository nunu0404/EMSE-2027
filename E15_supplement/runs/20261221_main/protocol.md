# E15 — exploratory supplementary analyses (run 20261221_main)

Written 2026-12-21 07:33 UTC, before any analysis script of this run was written and before any model call of this
run. T0 = 2026-12-21 07:31 UTC. All analyses here are exploratory and were designed after the existing
results had been seen. Existing runs are not changed; everything is written
under this folder. No external API call.

## 0. Inputs
- `inputs/`: the agreement and coverage tables to be reproduced, the script that wrote them (`check.py`) and the list
  of the 883 pairs (`pilot883.csv`). `paired.csv` is `E1_text_vs_image/results_dornfix/paired.csv`.
- Human reference: corrected Dorn-Java labels only (`labels_dorn_corrected/`). Samples 8,809 ⊃ 2,938 ⊃ 883
  (283 Java, 300 Python, 300 CUDA; `pilot883.csv`). Pairs are joined by language and the two snippet ids, never by id
  prefix; the stored direction (snippet_i, snippet_j) is restored from the server pair files. Ratings and strata are
  never part of a prompt.
- Images, ratings, models and environment: the server originals (`original_archive/`, read only) and the common runner
  `E2_E6/common/run_job.sh` (the runner of E2, E7, E10; BF16, greedy, `max_new_tokens` 24, no retry of parse failures).

## 1. Definitions used everywhere
- single-line parser (strict): stripped output equals `FINAL_VERDICT: A` or `FINAL_VERDICT: B`. last-verdict parser
  (lenient): last `FINAL_VERDICT` marker followed by A or B. A pair is accepted when both orders parse and name the
  same snippet; otherwise deferred. Parse failure and order disagreement are reported separately.
- Margin m = logit(A) − logit(B) at the verdict position; orders AB (m1) and BA (m2, same labels, snippets swapped);
  content score c = (m1 − m2)/2, position score b = (m1 + m2)/2. Score-average decision = sign of c; c = 0 or missing
  counts as wrong (and is reported).
- Intervals: 95% percentile, snippet-cluster bootstrap within language (pair weight = product of the two snippet
  multiplicities), 10,000 draws, seed 20261221; language means with equal weights; pooled pair counts reported
  separately. Common weights across the arms of one comparison.
- p values (only where a contrast is named below): two-sided bootstrap p = min(1, 2·min(#{d* ≤ 0}+1, #{d* ≥ 0}+1)/(B+1));
  Holm within the family named. Everything else is descriptive.

## 2. CPU analyses
C1 Agreement and coverage. `check.py paired.csv` (scope = full, text vs image_rerun, last-verdict) must reproduce
`inputs/agreement.csv` and `inputs/coverage.csv`; a separately written script recomputes them. Per judge: 2×2 accept/defer
counts, expectation under independent margins, Cohen κ, per language and pooled, interval as above (the expectation
is not a repeat-noise baseline). Selective accuracy: within language, pairs ranked by |c| descending (missing last,
ties by protocol_pair_id, fractional weight at the cut), c = 0 or missing wrong; image − text accuracy at 25/50/75/100%
with ranks recomputed inside every bootstrap draw. image_archive is never mixed in. Sensitivity: strict/last ×
stored/matched; cells whose conclusion changes are listed; a cell without raw strings is "not verifiable".
C2 Mean-bias removal (highest priority). Per judge × format × language: normalised-source groups are assigned to 5
folds (seed 20261221). For an evaluation pair, the training pairs are those with neither snippet group in the folds
of its two snippets; b̂ = mean over training pairs of (m1 + m2)/2 over pairs with both margins finite. No human
label is used. Rules compared side by side: (a) stored parser verdicts, (b) sign rule before correction (sign of m1 and
of m2 name the same snippet), (c) sign rule after subtracting b̂ from both margins, (d) score average c (invariant to
the subtraction; checked). Zero or missing = deferred for (b), (c). Reported: coverage, conditional accuracy, overall
correct rate, parse failures vs sign disagreements, overlap of accepted sets, accuracy at equal decided volume
(fractional at ties). Intervals recompute b̂ inside every draw. No claim of a pure position correction (A is always
the first position).
C3 Rater split-half (E14 A08). Reproduce the `corrected` rows of `ceiling_by_language_pool_bin.csv`; compare the
existing rule (both halves tied 0.5, one half tied 0) with agreement among pairs untied in both halves, tie shares and
effective denominators; the 430 Scalabrino pairs with 9 raters (4 vs 4 halves) first; a half mean that cannot be
computed because of missing ratings is separated from a tie. No same-panel assumption for the 1,843 cross-study Java
pairs. Not called an accuracy ceiling.
C4 Width reversal and added rows (E14 A10). Verify the strict / wrap_anchored / all_pairs counts (Qwen3 111/151 vs
689/1,290). New: among pairs accepted at 80 columns (Monokai 20 px), 60-column reversal rate by the signed number of
rows the 80-column winner gains over the other snippet (negative / 0 / 1–2 / 3+); deferral at 60 columns as a separate
outcome; if feasible a logistic model with 80-column length difference, language, rating difference and |c| at 80
columns, snippet-cluster intervals. Row gain and resizing cannot be separated causally.
C5 Reproducibility specification: renderer and font hashes, Pillow/Pygments versions, PNG size range, processor
pixel limits per model, checkpoint settings, p formula and Holm family of every analysis, licence and download path
per data source. Unlicensed originals and Brown individual tables are not distributed.

## 3. GPU priority 1 — repeated requests and P1 width sensitivity (883 pairs)
- G1a: Qwen2.5-VL-7B and Gemma4-12B; Monokai 20 px; both snippets at 80 or at 60 columns; A-first labels, both orders;
  prompts P0 (`prompt_B_readability_judge.txt`, sha 1eb486ba…) and P1 (`prompt_P1_minimal.txt`, sha b545f385…), fully
  crossed: 883 × 2 × 2 × 2 = 7,064 calls per model in ONE process on ONE device; call order = random permutation of
  pairs (seed 20261221), the eight calls of a pair consecutive in a balanced rotation of the four conditions. The
  runner has no cache between calls (each call is an independent `generate`).
- G1b: one more independent P0 80-column run (new process, new permutation seed 20261222) for these two models, and two
  independent P0 80-column runs (seeds 20261222, 20261223; separate processes) for Qwen3-VL-8B, Gemma-3-12B and
  InternVL3.5-8B. All runs of one model use one device (recorded). Existing grid outputs are compared only as
  "cross-device rerun" or "same-setting earlier run" and never counted as a new repeat.
- G1c (only if time allows): P1 80-column repeat for the two models; then the padded-canvas contrast.
- Analysis: single-line parser primary, last-verdict sensitivity. 3×3 transition tables (same snippet X / Y /
  deferred), share of 883 pairs whose outcome changes, reversals among pairs accepted in both, deferral transitions,
  parse failures. P0 vs P1 width-change rates on the same 883 pairs, also on pairs accepted in all four conditions.
  80→60 change vs 80→80 repeat only within model, pairs and settings.
- Named contrasts (family W, Holm over 4): per model (i) P0 width-change rate − P0 repeat-change rate, (ii) P1
  width-change rate − P0 width-change rate. A repeat rate of 0 is not read as "no noise in general".

## 4. GPU priority 2 — Java selection (data check first)
- The 108 Java candidates outside the 313 used snippets (Buse 1, Dorn 31, Scalabrino 76) are checked for source,
  rating mapping (corrected Dorn column), duplicates and readability of the source file. Inclusion rule, fixed now:
  a candidate is eligible if its source file exists, its rating row maps uniquely, its whitespace-normalised source
  differs from every other eligible Java snippet (one kept per duplicate group, existing snippets first), and it
  renders with the archive renderer without error. Using all 421 is not forced; exclusions are listed by reason.
- z within study from all eligible Java snippets; strata |Δz| in [0.2, 0.5), [0.5, 1), [1, ∞); 1,000 pairs per
  stratum without replacement, seed 42, pairs of identical normalised source excluded. Control sample: same algorithm
  and the same per-pair random priorities restricted to the 313 included snippets. Counts by existing/new snippet,
  same/cross source and stratum for both samples. The 191 excluded pairs are not replaced ad hoc.
- Calls: P0, 80 columns, text and image, both orders, matched environment (common runner), last-verdict; both samples
  on the same model and device; identical requests are run once and shared (request hash). Order of models: Qwen2.5
  and Gemma4 first, the others only if the time rule below allows. Reported per sample: deferral, overall correct rate,
  score-average accuracy, image − text difference, compared with common snippet weights; existing 2,809-pair values
  as a separate reference.
- Named contrast (family J, Holm over the models run): (image − text overall correct rate in the full-eligible
  sample) − (same in the control sample).
- If eligible sources or mapping fail: no inference; the missing list and by-source sensitivity within the existing
  sample are delivered instead.

## 5. Time rule
Computation stops at T0 + 20 h = 2026-12-22 03:31 UTC. The first 100 calls of every model give a measured ETA
(loading, queue and retries included). A comparison unit is started only if its ETA ends before the stop time; a unit
cut by the stop time is reported as incomplete and not analysed. Device classes are never mixed within a model.
