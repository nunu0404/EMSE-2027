figure_data.csv: one row per model x factor x subset x language.
Stacked bar: baseline_consistent_pct, changed_consistent_pct, order_discordant_pct,
parse_failure_pct (denominator n_completed; they sum to 100).
Point + interval: net_baseline_preference_pp = (baseline_consistent - changed_consistent)
/ n_completed * 100 with _ci95_lo/_ci95_hi (source-cluster bootstrap, 10,000 reps);
positive = baseline display preferred.  subset=changed: displays whose pixels differ after
decoding and after the model's own preprocessing (use for preference); subset=all: all 300.
language=equal_weight_mean is the mean of the per-language values; language=all pools counts.
composite has its own baseline file and must not be plotted on a common baseline axis.
