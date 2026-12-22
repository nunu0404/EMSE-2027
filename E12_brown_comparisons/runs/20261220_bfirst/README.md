# E12 extension: label order (B printed first) and the P0+ prompt, five judges

The main run (`../20261218_main`) and `../20261219_three_models` print label A first. This run asks the same 800 Brown et al. comparisons again with the labelled images in the other order (label B first) and, as a secondary condition, with the P0+ prompt (P0 plus "Choose the label printed before the preferred snippet. Labels may appear in either order.") in both label orders. Every call keeps the main-run call id, pair, order, label-to-method mapping and images; only the prompt text and the order of the two labelled blocks change. Judges, decoding (BF16, greedy, seed 42, 24 new tokens), runner and parsers are those of the earlier E12 runs. `protocol.md` was frozen before the first call (hashes in `logs/frozen_before_run.sha256`); the analysis code was hashed before the held-out choices were read (`logs/analysis_code_before_results.sha256`).

| condition | prompt | layout | role |
|---|---|---|---|
| `bfirst` | P0 | `[P0] ["Code B image:"] [B] ["Code A image:"] [A]` | primary |
| `p0plus_afirst` | P0+ | `[P0+] ["Code A image:"] [A] ["Code B image:"] [B]` | secondary |
| `p0plus_bfirst` | P0+ | `[P0+] ["Code B image:"] [B] ["Code A image:"] [A]` | secondary |

## Files
| Path | Content |
|---|---|
| `protocol.md` | frozen protocol |
| `code/e12_prepare_bfirst.py`, `calls/` | builds the three calls files from the main run's frozen calls; `calls/frozen.json` holds their hashes |
| `code/infer_job.sh`, `code/e12_freeze.py` | model calls (five models, one job on one 48 GB GPU slice); freeze (`raw/FROZEN_bfirst.json`, `raw/FROZEN_p0plus_afirst_p0plus_bfirst.json`) |
| `code/e12_analyze.py` | the earlier runs' analysis, run per condition (`code/diff_analysis_vs_20261219_three_models.txt`) |
| `code/e12_bfirst_check.py` | independent recount and a check of the calls against the main run |
| `code/e12_label_position.py` | letter-A and first-printed answers and the pair outcomes per model for A-first (earlier runs) and the three conditions of this run, and their differences |
| `code/analyze_job.sh` | runs the three scripts (`primary` or `all`) |
| `raw/` | model outputs and manifests, one pair of files per condition and model |
| `analysis/<condition>/` | per-call and summary tables, ranges over the participants and over the leave-one-method-out recomputations, `validation.log` |
| `analysis/label_position_*.csv`, `analysis/*.log` | label vs position table, differences, check logs |

The held-out choices are read from the main run's `private-cache/`, which is not shipped (see `../20261218_main/README.md`); for the same reason three result tables are not shipped: `analysis/*/pair_outcomes.csv`, `analysis/*/per_participant.csv` and `analysis/*/leave_one_method_out.csv`. Together with the shipped model choices, the last one is enough to compute the participants' individual choices. The analysis writes all three again; their ranges are in `per_participant_spread.csv` and `leave_one_method_out_range.csv`.

## Rerun
From the package root, after the main run's `private-cache/` and `blinded_inputs/` have been prepared (first two commands of `../20261218_main/README.md`):

```bash
R=E12_brown_comparisons/runs/20261220_bfirst
bash $R/code/analyze_job.sh all      # E12B_ANALYZE_OK
```

Model calls (GPU): `bash $R/code/infer_job.sh` (markers `E12B_PRIMARY_OK`, `E12B_INFER_OK`); they need the main run's rendered images, which are not shipped. Move the shipped `raw/` aside first, because the runner skips calls that are already present.

## Notes
- In A-first the letter A is printed first; in B-first it is printed second. Comparing letter-A and first-printed answers across the two orders separates a label preference from a position preference.
- As in the earlier E12 runs, no binomial interval or test is computed, and no result is called better or worse than chance.
