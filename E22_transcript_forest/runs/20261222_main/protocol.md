# E22: definitions, fixed before any value was computed

CPU only, stored outputs only. No existing file is changed.

- Forest: the final forest of RQ3a (`RQ3a_source_forest/runs/20261222_main/code/forest.py`, imported unchanged; both test folds of a pair are left out). Its source predictions must equal the stored `pair_predictions.csv`.
- The fitted models score features extracted from the transcripts (repeat 1), with the same call of the feature extractor as in E3: primary `archived_call`, secondary `language_aware`. The forest is never trained on transcripts.
- A pair with an empty transcript or with equal scores counts as wrong.
- 883 pairs; mean of the three languages with equal weight; paired bootstrap of `E2_E6/common/stats.py`, 10,000 draws, seed 20261216.
- The result replaces the value of the earlier forest whatever it is.
