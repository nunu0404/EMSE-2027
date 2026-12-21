figure_data.csv: one row per route x language (language 'mean' = equal-weight mean of the three
languages). Quality columns are percentages; denominators are all pairs of the language (N_pairs),
unjudgeable and invalid pairs included; values are pair means over the repeats present.
*_lo/*_hi: 95% percentile interval, snippet-cluster bootstrap. diff_vs_image_pp: K/N of the route minus
K/N of direct image judging in percentage points (negative = worse than direct image).
Timing columns: seconds, wall clock, per pair including both orders; s_per_1000_*: seconds for 1,000 pairs
as measured (transcripts reused inside a repeat) and the no-cache estimate (two transcriptions per pair).
Suggested axes: x = seconds per 1,000 pairs (log), y = K/N (%).
