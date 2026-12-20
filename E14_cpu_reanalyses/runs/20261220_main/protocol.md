# E14 protocol: reanalyses of existing outputs (CPU only, no model call)

Written 2026-12-20 before any E14 script exists. E14 makes no model call; it reanalyses outputs of E1, E2, E7 (five-judge grid), E8, E9, E9X, E12, E13, the prompt-variant runs and the original archive. Some of the counts quoted below were seen while the existing outputs were read; every analysis here is therefore labelled exploratory/post hoc in reporting, and every number is reported whatever its direction. Human reference: `labels_dorn_corrected/` (corrected Dorn-Java ratings) unless an analysis says otherwise. Existing result folders are read only; all outputs go to this run folder.

Common rules: one parser per table, named (strict primary, lenient alongside where both exist); bootstrap intervals use the snippet-cluster bootstrap of the source experiment (same B and seed as that experiment's analysis) unless stated; Holm correction within the family named in the analysis; ties (exact-zero averaged margin) get 0.5 credit as primary and count as errors in a sensitivity column wherever random completion is the comparator (A13). Each analysis writes `analysis/<id>/` CSVs and a `validation.log`; an independent check recomputes the headline counts of each analysis with separate code.

## Analyses

### A01 RQ4 from the five-judge grid

Rebuild RQ4 from the same-runner five-model grid (E7 20261217_other_models, analysis_dornfix plus raw). This covers Tables 10-13, the Fig. 3 counts, App. F.3, the RQ4a/b answers, §5.2-5.3, the abstract and the Conclusion. Use one parser per table and name it. Add per-model 3x3 correct/incorrect/deferred transitions for every grid contrast. Move the archived four-judge series to an appendix as a replication check, with its 94.9-97.1% verdict agreement. Gemma4 wrap-60 then becomes about 885 (lenient) or 914 (strict) changed outcomes with +21 or +10 correct, not 865/+6. InternVL3.5 loses yield at 60 columns (S +9.6, yield -6.5, Holm-significant), so 'small net change' is model-dependent. CPU, about half a day.

### A02 Noise floors

Noise floors for every count, in a four-tier table for all five judges: near-null (sigma=1; Gemma4 F1 0.918 vs 0.913), rubric-irrelevant (theme, type size), rubric-named layout (wrap, no indentation, no blank lines) and legibility (sigma=4). For each tier report fixed-order flips, reversals among jointly accepted pairs and review-status changes, reusing the existing flips_vs_theme Holm tests (wrap minus theme +3.2 to +9.3 pp, all Holm p<=0.001). For RQ1, set image-vs-text pair churn against same-display rerun churn (E1 rerun arm) and theme churn on the 2,938 shared pairs. Add the chance-expected churn or a kappa. Restate 3,525 and 865 as excess over these floors. CPU, about 1 day.

### A03 Margin stratification

Margin stratification of display reversals: reversals and flips by baseline |c| tercile or quartile for 5 judges x 16 contrasts, with bootstrap intervals. Verified on the grid raw files: Gemma4 wrap-60 reversals are 181/37/24 (low/mid/high tercile) vs 41/1/0 for Friendly; Qwen2.5 wrap-60 is 24/0/0; InternVL3.5 77/23/1. Report the share of reversals removed by keeping the top 50% or 75% of margins. Compare high-margin reversal rates for rubric-named vs rubric-irrelevant changes. This gives the mechanism claim (theme perturbs only near-ties; re-layout moves confident decisions) and practical guidance on which decisions to keep. CPU, 2-3 h.

### A04 Zero-training cue references

Zero-training cue references, pre-declared as a set to avoid selection: rules on mean non-empty line length, max line length, characters, line count and tokens, plus a layout-only forest (7 line + 3 indentation features, same two-endpoint exclusion). Add them to Tables 5, 7 and 17 with the E8 matched-coverage code and the same bootstrap. Verified: the mean-line rule gives 65.9% at full coverage (CUDA 69.7, Java 64.6, Python 63.3) and 77.2/74.1/69.5% at 25/50/75%. Also report judge accuracy split by whether the cue is right, a logistic model of the averaged choice on the line-length difference and the human z difference, and how often accepted choices follow the cue when it conflicts with the ratings (images 30-37%). Averaged image choices pick the shorter-line snippet in 53.9-59.2% of pairs, against 48.0-51.4% on text (verified). Frame RQ3a as zero-shot judge vs one-cue rule vs supervised forest. CPU, under 1 day.

### A05 Legibility thread (D under blur)

Legibility thread (RQ4a): report D (order-averaged agreement) under sigma=4 from the grid. It is unchanged for four judges (Qwen2.5 -3.6, Gemma4 -1.7, Gemma-3 +0.2, Qwen3 +1.6) and drops only for InternVL3.5 (-10.0, Holm-significant). Show that the Table 10 yield losses are mainly coverage losses. Link Gemma4 transcription F1 to grid verdicts (same environment) rather than archived verdicts. Add InternVL3.5 F1 when E9X finishes, as the contrast case. Pre-write both E10 outcome paragraphs now. CPU, a few hours.

### A06 RQ2b label arrangement

RQ2b re-analysis from E2 summary.csv. Report conditional and averaged accuracy by label arrangement per judge and instruction. Verified: Qwen2.5 P0 image with B first gives 36.5% [27.3, 46.8] conditional and 32.0% averaged, below chance, against 66.7% and 57.6% under P0+. Gemma-3 is partly inverted (51.5% averaged). State that the P0 decomposition is invalid for judges that do not follow the printed mapping, and make P0+ primary. Promote the format x position interaction: text favours the first position for all five judges (+18.9 to +50.9), and the image-text difference is -53.7, -40.8, -29.8, -21.4 (Holm p=0.002) and +3.2 for InternVL3.5 (n.s.). Add the E13 label effects (Opus 0.1, Sol -0.7, Haiku 9.3). Text and table work, about 2 h; finalise after X1.

### A07 RQ1 same-environment arm and mechanism

RQ1 primary arm and mechanism. Make the same-environment image rerun the primary image arm (+22.1/+3.0/-18.6/-1.6/+4.6, already computed) and keep the archive as a check. To examine why images beat text under averaging: tabulate averaged accuracy by format under both existing text templates (E1 on 8,809 pairs; E2 P0 and P0+ text on 883). Split margins into the shared first-position part b and the content part c; compare |b| vs |c| on text and images, and the accuracy of sign(c) within |b| strata. Report, labelled exploratory, the image advantage split by whether the shorter-line cue is right. CPU, about half a day.

### A08 Reference reliability (noise ceiling)

Reference reliability: rerun estimate_noise_ceiling.py on labels_dorn_corrected/ (minutes). The pre-fix half-vs-all values were Python 98.8, CUDA 98.7, Buse 98.3, Dorn-Java 96.8 and Scalabrino 80.5 (hard bin 59.4). Report per-language and per-pool ceilings, plus the Java results on within-benchmark Buse/Dorn pairs as a pre-declared sensitivity analysis. Flag Scalabrino small-gap and cross-benchmark Java pairs as weaker references.

### A09 Prompt-wording range

Prompt-wording range: rescore the P1/P2/P3 prompt-variant runs (Qwen2.5 and Gemma4, 3,000 pairs) on the corrected labels and add one robustness paragraph. Qwen2.5 deferral ranges 47.6 to 24.3% across wordings while D stays at 64.2-66.5%. Rewording flips 5-25% of fixed-order choices, comparable to display changes. CPU, about 2 h.

### A10 What the display manipulation delivers

What the display manipulation delivers to each model. The 60-column canvas is always 240 px narrower, 80.6% of snippets gain continuation rows, and 46.9% (CUDA 74.2%) already soft-wrap at 80 columns (all verified from grid_render_metadata.csv). Extend probe_inputs.py to the 17 grid conditions to give the effective glyph size at model input. Report wrap reversals on the canvas-only subset (no added rows in either snippet), a dose-response over added rows, and the reversal direction against renderer continuation-row counts. Add a sensitivity analysis on pairs where neither snippet wraps at 80 columns. CPU, 2-3 h.

### A11 E13 reversals among accepted decisions

E13 completion: add reversals among accepted decisions with bootstrap intervals and the repeat request as reference. Verified: wrap-60 Opus 58/714, Sol 73/728, Haiku 48/583; repeat 2/749, 0/759, 7/632. Fill the open-model cells from the complete grid. Replace the 'repeat flip = 0' assumption for open models with the cross-hardware floor (Qwen3 4.2%; Gemma4 48 vs 24 GB differ on 3.6% of raw outputs). CPU, about 1 h.

### A12 Policy guidance

Policy guidance from existing data. Compute the Jaccard overlap of accepted sets (baseline vs sigma=1) under strict and margin-top-k policies, and the share of display reversals that margin selection screens out. After E12-three-models finishes, replicate the RQ2a gain (averaging vs random completion) on the 800 Brown pairs for all five judges as an out-of-sample check (Qwen2.5 +0.6, InternVL3.5 +2.7 already). Optionally add a leave-one-out Bradley-Terry reference on the 800 votes, without redistributing the OSF data. CPU, about half a day.

### A13 Scoring consistency (tie rule)

Scoring consistency: wherever random completion is the comparator, give exact-zero averaged margins 0.5 credit as the primary rule and keep ties-as-errors as the sensitivity analysis (Qwen2.5 gain 2.83 vs 4.17). Use one tie rule across all D and averaging columns. Unify bootstrap B and seeds across sections, or state why they differ. CPU, 1-2 h.

### A14 Snippet-pool provenance

Snippet-pool provenance: report the source and inclusion rule per benchmark (Buse 99/100, Dorn-Java 90/121, Scalabrino 124/200). If the rule is unknown, say so and report kept-vs-dropped rating and length distributions. CPU, about 1 h.

## Not in scope
- No new inference. A05's E10 part waits for the running E10 run and uses its frozen analysis only.
- The serialization control (prompt separator) is not run; the prompt serialization is reported as a disclosed detail.
