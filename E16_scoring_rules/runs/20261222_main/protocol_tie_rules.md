# E10 under four tie / missing-score rules (post hoc sensitivity; written 2026-12-22 before any number of rules B–D was computed here)

Inputs: E10 `raw/` (Qwen2.5-VL-7B, Gemma4-12B; original, mask, shuffle), labels `labels_dorn_corrected/rq2_pairs_3000_seed42.csv` (2,938 pairs).
No model call. E10 files are read only. Six values of rule B (66.4, 55.9, 56.2; 67.7, 56.8, 53.9) from a preliminary calculation were known beforehand.

c = (m_AB − m_BA)/2 on the effective margins. Classes, set before any fill: missing = a margin is absent or not finite in at least one order;
tie = both margins present and c = 0 exactly; valid = both present and c ≠ 0 (correct when sign(c) points to the human-preferred snippet).
Parse failure (no verdict in the output, strict and lenient parser) and the token limit are counted separately from missing margins.

Rules (score per pair; accuracy = sum of scores / denominator)
- A (E10 protocol): tie 0.5, missing 0.5, denominator all pairs.  - B (common rule): tie 0, missing 0, all pairs.
- C: tie 0.5, missing 0, all pairs.  - D: valid pairs only; denominator = valid pairs of that screen (differs between screens).
  Contrasts under D compare two ratios with different denominators, as `cond_acc` in E10. D-common (secondary): valid in both compared screens.

Reference value under random direction ("fair random direction"): a valid pair scores 1/2 in expectation; ties and missing pairs keep the score of the
rule. Expected accuracy per language: A 0.5; B 0.5·valid/n; C 0.5·(valid + tie)/n; D 0.5; the mean uses the three languages equally. Each screen is tested
against the fixed 50% and against this reference value; the bootstrap recomputes the reference in every replicate.
For B this test asks whether correct > wrong among valid pairs, on the scale of all pairs.

Tests as in E10: snippet-group bootstrap within language (`stats.py`, B 10,000, seed 20261216, one weight matrix per language shared by all screens, rules and
models), equal-weight language mean, percentile 95% intervals, two-sided bootstrap p.
Families kept from E10: (i) screen contrasts of D: 3 tests per model × language-or-mean; (ii) against chance: 6 tests per model × language-or-mean
(D and cond_acc of three screens; strict-parser cond_acc unchanged by the rules). For the tests against the reference value the family has the same six
slots: D against the reference and cond_acc against 0.5. Rule A is the protocol result; B–D are post hoc. All rules are reported.

Checks: rule A equals `analysis_dornfix/{screen_metrics,contrasts,against_chance}.csv`; a second script with its own reader, classes and bootstrap (another seed).
