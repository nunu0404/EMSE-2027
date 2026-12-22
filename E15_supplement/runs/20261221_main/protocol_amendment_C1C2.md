# Protocol notes for C1 and C2 (written 2026-12-21 08:00 UTC, after the C1/C2 jobs; protocol.md is unchanged)

No analysis rule of protocol.md sections 1–2 was changed. The points below fix details the protocol left open; all
were written into the code before the jobs ran (hashes in `logs/code_c1c2_before_run.sha256`).

1. C2 folds. Within each language the normalised-source groups (cluster ids, sorted) are permuted with one
   `numpy.random.default_rng(20261221)` used for java, python, cuda in this order; fold = position mod 5. The folds
   depend only on the pair design, so they are the same for every judge and format (`analysis/C2_mean_bias/folds.csv`).
   Folds stay fixed across bootstrap draws; b-hat (15 fold-pair values per language) is recomputed with the draw's
   pair weights in every draw.
2. C2 equal decided volume. For a rule with accepted volume V in a language, the score-average comparison takes the V
   pairs with the largest |c|; a group of pairs tied in |c| at the cut enters with a fractional weight (tie groups, not
   pair-identifier order). C1 keeps the rule of `inputs/check.py` (ties by protocol_pair_id, fraction at the cut).
3. C2 also lists image_archive rows as a separate reference; they are never combined with image_rerun. Pooled-pair
   rows in `rules.csv` are counts and point values without intervals; intervals are given per language and for the
   equal-weight language mean.
4. C1 intervals. The separate script draws its own 10,000 cluster resamples (seed 20261221, per-language multinomial
   counts in one array), not the chunked draws of `inputs/check.py`. Counts, expectations and κ are identical to `inputs/agreement.csv`; κ
   interval bounds differ from it by at most 0.0014.
5. C1 sensitivity "conclusion changed" = the reading of the 95% interval (positive / negative / includes 0) differs
   from the primary cell (last-verdict, matched image run) for image − text acceptance, image − text overall correct
   rate, or κ.
6. Scheduling only: jobs 852 and 853 were submitted with a 3 h limit, which kept them pending; the limits were lowered
   to 40 min and 80 min (scripts unchanged) and both then ran on the gpu partition (8 CPUs each, about 2 min).
