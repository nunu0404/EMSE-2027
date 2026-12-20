figure_data.csv: one row per model x route x metric x language.
x axis: estimate (percentage points) with ci95_lo/ci95_hi (cluster bootstrap, 10,000 reps).
position_effect > 0: X chosen more often when shown first; label_effect > 0: X chosen more
often when its label is A (negative: label B preferred).
route=image/source: denominator = pairs with all 4 cells of that route valid (n_pairs_in_sample).
route=image_minus_source: denominator = pairs with all 8 cells valid.
language=all is the equal-weight mean of the three languages.
