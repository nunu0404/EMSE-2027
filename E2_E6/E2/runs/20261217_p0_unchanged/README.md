# E2, unmodified prompt P0 (run 20261217_p0_unchanged)

This run repeats the main E2 run (`../20261216_main`) with the judging prompt P0 exactly as in the paper, without the added sentence about label order. The only manipulation is which letter (A or B) is printed before which snippet. The design is 900 pairs in 8 cells (snippet order x label order x image or source route), 7,200 calls per model and five judges (qwen, gemma4, qwen3, gemma, internvl3_5), 36,000 calls in total. The frozen protocol is `protocol.md`; sample, decoding, parsing, estimands, bootstrap and Holm family (10 tests) are those of the main E2 protocol.

## Files

| Path | Content |
|---|---|
| `protocol.md` | Frozen design, prompt layouts, checks |
| `calls/e2_calls.jsonl`, `calls/frozen.json` | The 7,200 calls and their hashes |
| `raw/<model>__e2_calls.jsonl` | One line per call: output, parsed choice, verdict logits, input audit; `.manifest.json` holds environment and GPU per session |
| `analysis/`, `analysis_lenient/` | Strict parser (primary) and lenient parser: summary, cells, pair-level values, exclusions, figure data, `tables.tex`, `validation.log` |
| `analysis_dornfix/`, `analysis_lenient_dornfix/` | Same analysis with the corrected human labels (`labels_dorn_corrected/`); this is the analysis reported in the paper |
| `analysis_dornfix_original/`, `analysis_lenient_dornfix_original/` | Same with the original labels; `identity_check.log` confirms every value equals `analysis/` and `analysis_lenient/` |
| `audit/` | Label-position audit (qwen, qwen3, internvl3_5); `replication_vs_E1.csv`, first-label-A cells against the E1 records |
| `report/independent_check.log` | Recomputation from the raw records with separate code |
| `code/` | Scripts; `code/dornfix/` holds the copies used with the corrected labels, `DIFF.txt` their diff against the originals |

## Rerun

From the package root (CPU):

```bash
R=E2_E6/E2/runs/20261217_p0_unchanged
bash $R/code/analyze_job.sh                    # tests, strict and lenient analysis; prints ANALYZE_JOB_OK
bash $R/code/dornfix/analyze_job.sh            # original, then corrected labels; prints IDENTITY_OK and ANALYZE_JOB_OK
python3 $R/code/e2p0_replication_check.py      # writes audit/replication_vs_E1.csv
python3 $R/code/e2_independent_check.py        # writes report/independent_check.log
```

Model calls (GPU, one model at a time, finished calls are skipped): `bash E2_E6/common/run_job.sh <model> $R/calls/e2_calls.jsonl $R/raw`, success marker `JOB_EXIT ... rc=0`. They need the rendered images, which are not shipped because they show benchmark code.

## Notes

- The condition was specified after the main E2 results were known and is reported as a separate condition.
- P0 does not say what "A" refers to when the labels are printed in reverse order; a verdict is mapped to the snippet that carries the chosen letter, so answering by position appears as a label effect.
- The label-position audit (`code/label_audit_job.sh <model>`) rebuilds model inputs and also needs the rendered images and the model processor files.
