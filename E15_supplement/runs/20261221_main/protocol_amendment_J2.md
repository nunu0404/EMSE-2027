# Protocol amendment J2 (Java selection check, analysis) — fixed before any judge output on these pairs existed

Written 2026-12-21T07:47:33Z. protocol.md and protocol_amendment_J.md are unchanged. At this time raw/ holds no Java output
(no file matching raw/*java*); code/j_analyze.py was tested only on outputs fabricated from a fixed random generator in
a scratch directory outside the run (option --selftest), which are not results.

J2-1. Named contrast (family J). Per model: (image − text overall correct rate E in the full-eligible sample) −
(image − text E in the control sample), all three strata pooled (3,000 pairs per sample), last-verdict parser.
Two-sided bootstrap p by the formula of protocol section 1; Holm over the models that have both Java arms complete
when the analysis is run (family size = number of such models). The same contrast with the single-line parser is a
sensitivity row with its own Holm column and is not part of family J. Every other difference (image − text within a
sample, full − control per arm, difference in differences of S, D and conditional accuracy, strata, subsets) is
descriptive; a p value printed for it is labelled descriptive and is not adjusted.

J2-2. Weights. All pairs are Java, so there is no language mean. One bootstrap draw resamples the 421 eligible Java
snippets with replacement; the weight of a pair is the product of the multiplicities of its two snippets; the same
draw is used for both samples and both arms (common snippet weights). "Overall" is the weighted ratio over the pairs
of the sample (equal to the stratum mean at the point estimate, since each stratum has 1,000 pairs). 10,000 draws,
seed 20261221, 95% percentile intervals.

J2-3. Outcomes. Accepted = both orders parse and name the same snippet; deferral is split into parse failure and
order disagreement. E = accepted and equal to the human preference / all pairs; conditional accuracy = same /
accepted; S = deferred / all pairs. D uses c = (m_AB − m_BA)/2 with the margin field of the common runner
(effective_margin where the runner stores one, i.e. Gemma4, otherwise margin; the rule of the E1 analysis); c = 0 or a
missing margin counts as wrong and is counted. No sampled pair has a tied human preference (|Δz| ≥ 0.2).

J2-4. Shared pairs. The 1,632 pairs in both samples are scored in both from the same output (one request, one run).

J2-5. References, never pooled with the new runs. (a) Existing 2,809 Java pairs: S, E, D of text and image_rerun from
E1 results_dornfix/paired.csv (stored parser, unweighted), labelled as an earlier run on a different pair set and
strata; plus, for sampled pairs that are also among the 2,809, the count of equal outcomes and reversals against that
earlier run. (b) The 90 requests of calls/java_shared_requests.csv: new vs earlier output compared as a repeat (raw
string, last verdict, margin), with the earlier device taken from its manifest when reported.

J2-6. Subsets of the full-eligible sample: number of new snippets in the pair (0/1/2) and same-source vs cross-source,
same quantities, descriptive.

J2-7. A model is analysed only if both arms have all 8,736 records; others are listed as skipped.
