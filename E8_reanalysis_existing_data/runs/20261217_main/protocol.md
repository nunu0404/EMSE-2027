# E8 — re-analysis of existing RQ1 data (frozen 2026-12-17 before computing any result)
No model call. Inputs are read-only files of the public package (`original_archive/`):
`results/rq1_viability/pair_level/pair_level_{5model_battery_45000,3model_extension_27000}.csv`,
`data/features_and_baseline_predictions/java/ml_replication/canonical_pairwise_predictions.csv`
(value of record; not the stale 9-model file), `data/pairs/rq1_pairs_9000_seed42.csv`.
Judges: the five primary models (Gemma4-12B, Qwen2.5-VL-7B, InternVL3.5-8B, Gemma-3-12B, Qwen3-VL-8B).
References are the original rating-derived references, unchanged.

## Part A — comparison at matched coverage (when to reject, when to average)
- VLM confidence: |c|, c = (m_AB − m_BA)/2 as stored (`content_margin`); VLM decision: sign of c (`debiased_correct`).
- Baseline confidence: |predicted_score_i − predicted_score_j|; decision: its sign (`is_correct`).
- Selection at coverage q keeps the q·N most confident pairs within a language. Ties at the cut are included
  fractionally (expected value under random tie-breaking) because bf16 margins take few distinct values.
- Reported per judge and language, and as the equal-weight mean over languages:
  1. accuracy–coverage curves for coverage 5%…100% (VLM by |c|; each of the three baselines);
  2. at the judge's own strict coverage V/N: (a) strict-rejection accuracy on accepted pairs (A_valid),
     (b) order-averaged accuracy on the top-V pairs by |c|, (c) baseline accuracy on its own top-V pairs,
     (d) baseline accuracy on the pairs the judge accepted, (e) baseline accuracy on all pairs;
  3. contrasts: **primary** (b) − (c) against the reference per-language best baseline
     (MLP Java, voting Python, SVR CUDA); secondary (a) − (c), (a) − (d), (a) − (b), and (b) − (c) for the other
     baselines.
- Uncertainty: two-endpoint snippet-cluster bootstrap (whitespace-normalised source groups within language),
  seed 20261216, 10,000 replicates, 95% percentile. The selected set is held fixed across replicates
  (conditional on the observed confidence ranking). Holm over the 15 primary tests (5 judges x 3 languages).

## Part B — baseline chosen on the evaluation pairs
- All three baselines per language are reported, with D − baseline and intervals, not only the best one.
- Selection separated from evaluation: 2,000 random splits of a language's source groups into halves; the baseline
  with the highest accuracy on pairs inside half 1 is evaluated on pairs inside half 2 (pairs across halves unused).
  Reported: how often each baseline is chosen, mean held-out accuracy of the chosen baseline, of the published
  best, and mean D − chosen for each judge (with the 2.5–97.5% range over splits, a descriptive spread and
  not a confidence interval).
- Optimism of "best of three": mean over bootstrap replicates of max_b acc*_b minus max_b acc_b.

## Limits fixed in advance
Baselines are out-of-fold snippet scorers that approximate published models (unchanged). Selection sets are
conditional on the observed ranking. No new data, no change to the package.
