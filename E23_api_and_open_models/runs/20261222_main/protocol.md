# E23: pair outcomes of the API models and of the open judges on the same 883 pairs

Post hoc. Stored responses only: no model call, no existing file is changed. The pooled counts of E13, the open-judge counts of E21 and the reversal counts of E14 (A11) were known when this was written; the intervals, the values without refused pairs and the open-judge values in this form were not computed.

**Pairs.** The 883 pairs of E13 (Java 283, Python 300, CUDA 300).

**Outcome of a pair in one condition.** Snippet i or snippet j if both orders (AB, BA) give a verdict for the same snippet; otherwise deferred. A missing verdict or a refusal makes the pair deferred.

**Between two conditions.** Changed: the outcomes (i, j, deferred) differ. Reversal: accepted in both, other snippet. Entered deferral: accepted in the first, deferred in the second. Left deferral: the other way round. Changed = reversal + entered + left.

**Parser.** Last verdict (`lenient`) is primary, as fixed in E13 Amendment 1; single line (`strict`) is reported beside it.

**API models** (E13 raw files): source vs base, base vs repeat, base vs wrap60, base vs blur4, base vs labelswap.
- Subsets: all pairs; pairs without a refusal in any of the 12 calls of the model (only Opus 5.5 refused); each language.
- Measures: share of pairs whose outcome changed; reversals among the pairs accepted in both conditions; excess over the repeat = share changed in the comparison minus share changed in base vs repeat, paired by pair.

**Open judges**, same pairs and measures:
- text vs image: E1 requests of the matched-environment run (`E1_text_vs_image/results/raw`, arms `text` and `image`), 48 GB slices;
- 80 vs 60 columns: E7 grid (Qwen3-VL-8B from its 24 GB run, the other judges 48 GB slices);
- identical request repeated: E15 G1, same 24 GB slices, new process and new call order; secondary, the image request of E2 (P0) against the same request in the E7 grid (another run, for some judges another slice size).

**Summaries.** Pooled over the pairs, and mean of the three languages with equal weight.

**Intervals.** 95% percentile bootstrap over snippet source groups within language, 10,000 draws; `pair_weights` of `E2_E6/common/stats.py`, seed 20261216 started anew for each language, the scheme of E13. The same draws serve all models and comparisons. Subsets use the draws of the full set. No p values, no correction for the number of comparisons, no test between API and open models.

**Checks.** A second script reads the raw outputs with its own verdict pattern and its own label mapping and must give every count; intervals are compared with a bootstrap of another seed. The E21 and A11 counts must come out again.

**Request layout.** The order of the parts of the E13 source and image requests is read from the call file.
