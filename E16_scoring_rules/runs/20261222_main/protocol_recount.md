# Second count of four main results (written before the script was run)

CPU only, from stored raw outputs and `labels_dorn_corrected/`. No code is shared with earlier analysis scripts
(standard library, numpy). Gold = `human_preference` of the corrected pair files.

Verdicts are parsed again from `raw_output`. Single-line rule: the stripped output is exactly `FINAL_VERDICT: A|B`.
Last-verdict rule: last `FINAL_VERDICT: A|B`, compared with the stored archive verdict. Accepted = both orders readable
and the same snippet. Deferred = everything else. Reversal = accepted in both states with different snippets.
Entry = accepted to deferred. Exit = deferred to accepted.

1. RQ1: 8,809 pairs, text to image, matched run (E1). Stored archive verdicts primary (the parser of E1), single-line rule
   alongside. Counts, total rate, Cohen's kappa of the two deferral indicators.
2. RQ4b: 2,938 pairs, 80 to 60 columns (Monokai, 20 px). Single-line rule primary, last-verdict alongside.
   Every count is derived from the 3x3 table (matches the rating / does not / deferred).
3. Row gain: added rows of a snippet = rows at 60 minus rows at 80 columns, counted from the source text (tabs to four
   columns, each logical line takes max(1, ceil(length/width)) rows) and compared with the render metadata.
   Row gain of a pair = added rows of the snippet chosen at 80 columns minus added rows of the other snippet.
   Groups: Fewer (<0), Equal (0), 1-2 more, 3+ more. Rate = reversed / accepted at both widths, pairs pooled.
   Difference 3+ more minus Fewer. The equal-weight language mean is a second version. Exploratory.
4. Theme and width: 60 columns, Friendly, monochrome against the default. Total changes / 2,938; reversals / pairs
   accepted in both states; reversals on the pairs accepted in all four displays. Differences 60 minus theme.

Intervals: 95% percentile, 10,000 draws of snippet groups (language, whitespace-normalised source) within language, pair
weight = product of the two group counts, one draw per language shared by all quantities of a model, seed 20261222.
Two-sided bootstrap p = min(1, 2(s+1)/(B+1)). Holm for item 3 over the five models and for item 4 over the ten
60-minus-theme contrasts of each quantity; both families were chosen for this check, after the results were known.
Comparisons with earlier numbers: counts must be equal; interval ends are compared and the largest gap is reported.
