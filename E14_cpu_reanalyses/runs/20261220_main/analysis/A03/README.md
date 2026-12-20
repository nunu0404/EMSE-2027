# A03 Margin stratification of display reversals (exploratory / post hoc reanalysis)

Source: E7 `20261217_other_models` five-judge grid (Qwen3-VL-8B raw in `20261219_qwen3_24gb/raw`), 2,938 analysed
pairs (corrected-label pair set; reversals and flips use no label). No model call.

## Code and run
- `code/a03_margin_strata.py` (imports `code/a01_common.py`, i.e. the unchanged E7 loaders/parsers), run by
  `code/a01_a03_job.sh a03` (Slurm job 737, marker `E14_A03_OK`).
- Cross-check inside the run: per-language flip and reversal totals of every single-contrast group equal
  `analysis_dornfix/flips_{lenient,strict}/flips_by_group.csv` (asserted).
- Independent check: `code/check_a01_a03.py` (job 745, `independent_check.log`, `E14_CHECK_A01_A03_OK`): 640 tercile
  rows, 480 joint-tercile rows, 320 screening rows, 0 mismatches.

## Definitions and choices
- c = order-averaged effective verdict-token margin (m_AB - m_BA)/2 at the baseline rendering (monokai dark, 20 px,
  wrap 80), exactly as `e7b_analyze.pair_measures` (missing margin -> 0). |c| does not depend on the parser.
- Reversal = pair accepted under the baseline and under the other condition with a different chosen snippet
  (source measure `accepted_in_both_but_different_snippet`); rate per jointly accepted pair.
  Flip = fixed-order flip (source `fixed_order_flip`); rate per presentation parsed under both conditions.
- Contrasts: the 16 conditions against the baseline.
- **Primary strata**: terciles of baseline |c| over all 2,938 pairs, one set of cut points per judge, pooled over
  languages, value-based (`pd.qcut` on the values; tied margins stay in one stratum, so stratum sizes differ
  slightly; `strata_cutpoints.csv`). The strata are the same for every contrast and for reversals and flips.
  Secondary: quartiles (same rule); terciles among the jointly accepted pairs of each contrast (`strata_joint_*`),
  which is the definition behind the protocol's verified counts.
- Parsers: lenient primary (as the source flip tables), strict alongside (`*_strict.csv`).
- Intervals: pooled ratio over languages, 95% percentile interval from the source's snippet-cluster bootstrap
  (per-language weights, seed 20261216, B 10,000, as `e7b_analyze.metrics`); strata held at their sample values.
  The source flip tables report the equal-weight language mean instead; pooled counts were chosen here because the
  headline quantities are counts.
- Screening: keep a pair if baseline |c| >= the (100-k)th percentile (k = 50, 75; ties kept, so 50.2-51.2% and
  75.3-76.9% of pairs are kept). Reported: share of reversals and flips outside the kept set (bootstrap interval for
  reversals), share of jointly accepted pairs lost, reversal rate among kept pairs. Secondary "both displays": each
  display keeps its own top k% and a reversal survives only if the pair is kept under both.
- Rubric comparison: rubric-irrelevant = Friendly/20/80, Mono/20/80 (theme), monokai/24/80 (type size);
  rubric-named = monokai/20/60 (wrap), no indentation, no blank lines; rates pooled over the three contrasts of a
  group; difference named - irrelevant; bootstrap p (`stats.boot_p`), Holm over the five judges within (parser,
  measure, stratum). Primary: lenient, reversals, high tercile. Other cells are secondary.

## Anchor reproduction (`anchor_reproduction.csv`)
The protocol's verified counts are reproduced with 3,000 presented pairs, the recorded `margin` field (for Gemma4
the pre-softcap logit difference; identical to the effective margin for the other judges), lenient parser and
terciles among jointly accepted pairs: Gemma4 wrap-60 181/37/24, Friendly 41/1/0; Qwen2.5 wrap-60 24/0/0.
InternVL3.5 wrap-60 gives 81/19/1 with ties at a cut point assigned down, 77/23/1 with ties assigned up and 79/21/1
with rank order (margins are heavily tied: 9% unique |c| values among the accepted pairs), so the verified 77/23/1
corresponds to the ties-up rule. These anchor counts are not the primary definition (different pair set, margin and
strata).

## Results (lenient, 2,938 pairs, primary tercile strata; low/mid/high reversal counts)
| Contrast | Qwen2.5-VL-7B | Gemma4-12B | InternVL3.5-8B | Gemma-3-12B | Qwen3-VL-8B |
|---|---|---|---|---|---|
| wrap 60 (monokai/20/60) | 17/6/0 | 126/84/23 | 45/43/10 | 81/89/26 | 67/74/20 |
| Friendly/20/80 (theme) | 3/1/0 | 30/9/0 | 11/1/0 | 50/19/0 | 25/14/0 |
| Mono/20/80 (theme) | 3/1/0 | 55/10/0 | 13/4/0 | 55/29/1 | 26/9/0 |
| monokai/24/80 (type size) | 12/5/0 | 31/4/0 | 18/6/0 | 54/22/4 | 31/17/3 |
| no indentation | 11/3/0 | 79/44/2 | 22/12/1 | 66/43/11 | 44/30/3 |
| no blank lines | 7/4/0 | 64/14/0 | 24/13/2 | 56/39/8 | 47/17/2 |
| blur σ=4 | 26/43/36 | 134/112/41 | 50/94/50 | 122/201/132 | 69/129/47 |

High-tercile reversal rate, wrap 60 (95% CI): Qwen2.5 0.0%, Gemma4 2.5% [0.9, 4.7], InternVL3.5 1.2% [0.2, 2.9],
Gemma-3 2.9% [1.1, 5.4], Qwen3 2.4% [0.8, 4.9]; both theme contrasts and type size have 0-4 high-tercile reversals per
judge (rates 0.0-0.4%). Strict-parser counts differ by at most 6 per cell (Gemma4); other judges identical.

Joint-accepted terciles (secondary; 2,938 pairs, effective margin), wrap 60 / Friendly: Qwen2.5 23/0/0 / 4/0/0,
Gemma4 177/40/16 / 38/1/0, InternVL3.5 79/19/0 / 12/0/0, Gemma-3 146/37/13 / 66/3/0, Qwen3 123/25/13 / 39/0/0.

Screening by baseline |c| (share of reversals removed, keep top 50% / top 75%):
wrap 60: Qwen2.5 91.3 / 34.8, Gemma4 79.4 [69.5, 88.1] / 34.8 [24.2, 46.1], InternVL3.5 68.4 / 29.6, Gemma-3 67.9 /
18.9, Qwen3 68.9 / 26.7; Friendly/20/80: 100 / 75.0, 97.4 / 53.8, 100 / 58.3, 91.3 / 37.7, 97.4 / 41.0. Cost at top
50% for wrap 60: 16.8, 37.5, 21.5, 30.4, 29.2% of the jointly accepted pairs are dropped. Full table:
`screening_lenient.csv`.

Rubric-named minus rubric-irrelevant, high tercile, reversal rate (primary; Holm over five judges):
Qwen2.5 0/2,413 vs 0/2,517, 0.0 pp, Holm p 1.0; Gemma4 25/2,852 vs 0/2,930, +0.88 [0.32, 1.63], 0.001;
InternVL3.5 13/2,588 vs 0/2,779, +0.50 [0.12, 1.08], 0.005; Gemma-3 45/2,729 vs 5/2,842, +1.47 [0.60, 2.64], 0.002;
Qwen3 25/2,620 vs 3/2,802, +0.85 [0.22, 1.71], 0.012. Low, mid and all-strata rows and the flip rows are in
`rubric_named_vs_irrelevant_{lenient,strict}.csv`.

Blur σ=4 (legibility) places a large share of reversals in the high tercile for every judge (e.g. Qwen2.5 36 of 105,
Gemma-3 132 of 455), unlike the layout and theme contrasts.
