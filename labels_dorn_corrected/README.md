# Corrected human labels

In the original 552-snippet table, the mean ratings of the 90 Dorn Java snippets had been read from the rating
column of the preceding snippet in `DatasetDorn.zip`. The files here use the correct column (file k → column k − 100,
the rule already used for Dorn Python and CUDA) and are read by every analysis folder ending in `_dornfix`.

Each file has exactly the columns of the original it replaces:

| File | Replaces | Rows kept | Java pairs whose preference changed |
|---|---|---|---|
| `rq1_pairs_9000_seed42.csv` | `original_archive/data/pairs/` | 8,809 of 9,000 (Java 2,809 of 3,000) | 482 |
| `rq2_pairs_3000_seed42.csv` | `original_archive/data/pairs/` | 2,938 of 3,000 (Java 938 of 1,000) | 158 |
| `E2_scoring_ONLY.csv` | `E2_E6/E2/scoring_ONLY.csv` | 883 of 900 (Java 283 of 300) | 50 |
| `E3_scoring_ONLY.csv` | `E2_E6/E3/scoring_ONLY.csv` | 883 of 900 (Java 283 of 300) | 50 |
| `snippets_552_with_human_ratings.csv` | `original_archive/data/snippets/` | 552 (90 Java ratings and z scores corrected) | — |

Rule: a Java pair whose corrected |Δz| is below 0.2, the threshold used when the pairs were sampled, is removed; in the
kept Java pairs the preference, z scores, |Δz| and difficulty stratum take the corrected values. Python and CUDA rows
are unchanged, and no model output is changed.

`original/` holds byte copies of the five original files. Each `_dornfix` job runs once on these (and checks that the
result equals the plain analysis folder) and once on the corrected files.

`tables/` gives the change in readable form:

| File | Content |
|---|---|
| `snippet_ratings_old_vs_corrected.csv` | per snippet: old and corrected mean rating, z scores and stratum score, archive file and column used, number of ratings |
| `pair_labels_old_vs_corrected.csv` | every pair of the four pair sets (13,800 rows): old and corrected preference, \|Δz\|, stratum, and whether it is kept |
| `excluded_pairs.csv` | the 287 removed pairs (rq1 191, rq2 62, E2 17, E3 17) |
| `summary.json` | the counts above |
