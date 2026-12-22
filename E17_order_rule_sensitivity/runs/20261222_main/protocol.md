# E17: display reversals under other decision rules (post hoc, exploratory; stored responses only)

Written 2026-12-22 before the numbers of R2–R5 were computed. The R1 numbers for all judges already existed (E14 A03, 2026-12-20).
No model call.

Data: E7 five-judge grid (`20261217_other_models`; Qwen3-VL-8B from `20261219_qwen3_24gb`), 2,938 pairs with corrected labels.
Baseline display: Monokai, 20 px, 80 columns. RQ1 part of R2: E1 `results_dornfix/paired.csv`, text vs the image run in the matched
environment, 8,809 pairs.

Definitions
- c = (m1 − m2)/2 for snippet_i: the verdict-token score difference (label A minus label B) in the order i-j minus the one in the
  order j-i, divided by 2. c > 0 selects snippet_i, c < 0 snippet_j. It does not depend on the parser.
- No choice under score averaging: c is exactly 0, or a score is missing in one of the two orders. Both are counted, separately.
- Accepted: both orders give a readable verdict for the same snippet. Reversal: accepted under both displays, different snippet.
  Review change: accepted under exactly one of the two displays (entry = accepted at baseline, deferred after the change; exit = reverse).
- Parsers: single_line (the whole output is one verdict line) and last_verdict. Both reported.
- Rates are pooled over the languages with all analysed pairs as the denominator unless a row says otherwise.
- Intervals: 95% percentile, bootstrap over snippet source groups within language, 10,000 draws, seed 20261216, the weights of
  the source experiment (E7: `e7b_analyze.metrics`; RQ1: `e1_analyze.bootstrap_weights`). Bins, cut points and selections stay at their
  sample values.

R1 Terciles of |c| at baseline over the 2,938 pairs (value-based, tied values stay together; missing score counts as |c| = 0). Per bin: pairs
accepted at 80 and at 60 columns, and reversals. Top half: keep pairs with |c| >= the sample median. Reported: reversals removed, verdicts dropped.
R2 Pairs whose sign of c differs from the baseline, for the nine display changes. A pair without a choice under either display is not
counted as changed and is listed. Intervals for 60 columns, both themes, and 60 columns minus each theme.
R5 Reversals / 2,938 and review changes / 2,938: 60 columns minus each theme.
R3 For each judge and parser: K = pairs accepted with the same snippet at 80 and 60 columns. Compared rule: pairs accepted at
baseline, the K with the largest |c|; pairs tied at the cut share the remaining places equally (expected counts). Reported: K, disagreements with
the human preference, reversals at 60 columns that remain.
R4 Terciles of the absolute human rating difference (`abs_z_diff`, value-based, pooled over languages); deferral rate at baseline. Secondary: the
near / middle / far groups of the label file.

Checks: R1 against the E14 A03 files; E7 reversal and change counts against the display table; one E1 interval per judge against
`paired_deltas_ci.csv`; a second script (`check.py`) that reads the raw files with its own parser and its own bootstrap (another seed).
