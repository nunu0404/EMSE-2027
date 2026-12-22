# E20 — Is the row-gain effect of a width change a property of unstable pairs? (frozen before any E20 number was computed)

CPU only; stored responses of the five-judge grid (E7); no model call. Known beforehand: the C4 table (reversal at 60
columns by row gain, five judges) and the C4 logistic models (which already hold |score difference| as a covariate).
Not known: any theme count by row gain, and any count by row gain inside score-difference groups.

## Common definitions (unchanged from C4)
- 2,938 pairs, corrected Dorn-Java labels, five judges, strict parser (primary), lenient parser (secondary).
- Baseline cell C80 = Monokai 20 px, 80 columns. Accepted = same snippet chosen in both orders. Reversed = accepted in
  both cells, other snippet. Reversal rate = reversed / accepted in both cells. Deferral in the changed cell among pairs
  accepted at C80 is reported as a separate outcome.
- Row gain = (continuation rows at 60 - at 80 of the C80 winner) - (same for the other snippet).
  Bins: negative / 0 / 1-2 / 3+. Extra bin: "-3 or less" (mirror of 3+).
- Intervals: 95% percentile, snippet-cluster bootstrap within language, 10,000 draws, seed 20261221, one weight matrix for
  all judges, cells and bins. Pair-pooled rates (primary); mean of the three languages (secondary). No p values.

## Analysis 1 — same split, theme change instead of width change
- Width change: C80 -> Monokai 20 px 60 columns. Theme changes: C80 -> Friendly 20 px 80 columns; C80 -> Mono-light 20 px
  80 columns. Rows, wrapped rows, image width and image height are equal across the three themes for all 552 snippets.
- The row gain of a pair is the one it WOULD have at 60 columns; it is the same number in all three contrasts.
- Primary quantity: D = reversal rate(3+) - reversal rate(negative), for width, for each theme, and for the mean of the two
  themes; and the difference D(width) - D(theme mean).
- Secondary: 3+ minus all other bins; 1+ minus negative; 3+ minus "-3 or less"; rate ratio 3+/negative; the same on pairs
  accepted in all four cells (one population for all contrasts); deferral.
- Reading rule, per judge: "width only" if the interval of D(width) - D(theme mean) is above 0; if D(theme mean) is also
  above 0 the effect is "larger for width, but present for theme"; if the interval contains 0, "not separated".

## Analysis 2 — row gain within groups of equal model confidence
- |c| = absolute order-averaged score difference at C80. Groups: tertiles of |c| among the pairs accepted at C80, per
  judge and parser; cuts from the full sample, fixed over the draws.
- Primary quantity: D (3+ minus negative, width change) in each tertile, and the stratum-adjusted D (Mantel-Haenszel
  risk difference over the three tertiles, weights recomputed in every draw).
- Secondary: adjusted D over ten |c| groups; 1+ minus negative; the reversal rate by tertile within each bin; mean |c| per
  bin within each tertile (remaining imbalance); the same adjusted D for the theme mean.
- Reading rule, per judge: "remains" if the interval of the tertile-adjusted D is above 0; "disappears" only if the adjusted
  D is less than half of the crude D and its interval contains 0; otherwise "undecided".
- All judges are reported whatever the result. Cells with few reversals are reported as counts.

Independent recount: own reader, verdicts re-parsed from the raw output, plain counting; all counts must agree.
What this cannot show: a narrower canvas also changes the image size, so row gain and resizing are not separated.
