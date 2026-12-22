# Amendment C3/C4 to protocol.md (written 2026-12-21, after the C3/C4 job; protocol.md itself is unchanged)

Operational choices and departures for the CPU analyses C3 and C4. None was made after looking at a result in order
to change it; items 3–7 were fixed in the code hashed in logs/code_c3c4_before_run.sha256 before the run.

1. Submission. The job was first submitted as job 848. It stayed pending (reason Priority) behind queued
   GPU jobs, was cancelled before it started, and the identical script was submitted with
   `sbatch -p debug -c 4 --mem 16G -t 0-01:55:00` (job 851). Same code hashes, no output from job 848.
2. No p values are reported for C4: the protocol names no contrast for C4. All C4 intervals are descriptive.
3. C4 denominators. "Reversal rate" = reversed / pairs accepted in both cells (the E14 A10 definition). Deferral at 60
   columns has the denominator "accepted at 80 columns". A third column gives reversals over "accepted at 80 columns".
4. C4 aggregation. Both the pair-pooled rate (the convention of the E14 A10 counts being verified) and the
   equal-weight mean of the three language rates (protocol section 1) are reported, plus per-language rows.
5. C4 extra bins outside the four named bins (flag `primary_bin` = False): all, positive (1+), unequal, and gain 0
   split into "no row added to either snippet" and "equal positive number of rows added to both".
6. C4 logistic model, definitions not fixed by the protocol: 80-column length difference = rendered rows at 80 columns
   of the winner minus the other snippet, per 10 rows; rating difference = z score of the winner minus the other
   (within-dataset z, corrected labels); |c| at 80 columns divided by its SD among the judge's accepted pairs; language
   = indicators for Python and CUDA (Java reference); row gain entered linearly (per row) and, separately, as the four
   bins (0 as reference). Unpenalised maximum likelihood (own Newton/IRLS implementation; statsmodels is not
   installed). A bootstrap draw that does not converge or has a coefficient above 15 in absolute value is dropped and
   counted (`boot_draws_not_converged`). Two outcomes: reversal among pairs accepted in both cells; deferral at 60
   columns among pairs accepted at 80 columns.
7. C3 intervals. Two kinds are given and labelled: percentiles across the rater splits (the kind in the existing
   table; rater-assignment variability only) and a snippet-cluster bootstrap (10,000, seed 20261221) of the
   split-averaged pair values. For the Scalabrino pool all 315 distinct "one rater out, 4 vs 4" splits are enumerated
   in addition to the 1,000 random splits of the existing analysis.
8. C3 wording. In the three Dorn matrices a "rater" is a matrix row (a rating session; about 5 ratings per row, 95.7%
   of cells empty), so each half mean rests on about 80–130 ratings per snippet, not on 2,480 complete raters.
