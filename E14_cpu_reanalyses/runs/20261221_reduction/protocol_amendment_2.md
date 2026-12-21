# Amendment 2 (2026-12-21, written before the scripts below were written or run)

Requested additions for the manuscript rewrite. Same rules as the protocol: existing outputs only, no model calls,
descriptive, post hoc and exploratory. Script `code/extra.py`; checks inside the script must pass.

R7 Larger type. Default (monokai, 20 px, 80 columns) versus monokai 24 px, 80 columns in the five-judge grid: change
in coverage (= minus change in S), in E and in D with interval and Holm p, copied from
`analysis_dornfix/delta_vs_baseline.csv` (strict primary, lenient listed). Replaces the archived "larger type raised
Qwen2.5 coverage by 10.7 points and yield by 7.0".

R8 Sample inclusion and unique snippets. Using `pair_id` (snippet pair key) and the label files in
`labels_dorn_corrected/`: whether 3,000 / 2,938 grid pairs are contained in the 9,000 / 8,809 main pairs and the
900 / 883 label-and-transcription pairs in the 3,000 / 2,938 grid pairs (and in 9,000 / 8,809); number of unique
snippets (snippet ids) and unique whitespace-normalised source strings per set and language; the E3 image count
(`E2_E6/E3/runs/20261216_main` inputs) versus unique snippets of the 900 and 883 pairs; the E5 300 programs against the
552 snippets. Reported, not corrected.

R9 Figure 5 case. For Gemma4 in the grid, pair u3_0775 at 80 and 60 columns: raw output, strict and lenient choice of
each presentation order, the image files (path, sha256) shown in each order, and the snippets' human mean ratings and
z scores (corrected labels). The four PNG files are copied to `analysis/R9_fig5/images/`. The same fields for all
Gemma4 Java pairs that reverse between 80 and 60 columns under both parsers are written to a CSV (candidates).

R10 Representative responses for R6. For every R6 class, the number of responses, the denominator and the first
three responses in call-id order (full text), with the classification rules written next to the counts.

R11 Supplement extracts. Copies (no recomputation) of the E10 (masking, shuffling) and E9/E9X (transcription token F1)
result CSVs that the results document cites, into `analysis/R11_supplement/`, with a file list and sha256.

R12 Within-dataset subset of the width transition table. The manuscript states that excluding cross-dataset pairs
leaves 2,320 pairs and 503 to 857 changed outcomes per judge. Recount: grid pairs (2,938) minus Java pairs whose two
snippets come from different datasets; per judge the number of pairs whose outcome (correct / incorrect / deferred,
strict parser) differs between 80 and 60 columns, on all 2,938 pairs (must equal Table 12: 659, 988, 1,020, 914, 949)
and on the subset.
