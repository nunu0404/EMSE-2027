# E7b: full RQ2 rendering grid for five judges

This run gives five vision-language judges the full RQ2 rendering grid of 17 conditions: 12 renderings (three colour themes x font size 20/24 x wrap width 80/60), two layout removals (no indentation, no blank lines) and three Gaussian blurs (sigma 1, 2, 4). Every judge receives the same frozen call files of `../20261217_main/calls/`: per condition 3,000 pairs (1,000 each for Java, Python and CUDA) in both orders, 6,000 calls, so 102,000 calls per judge; BF16, greedy decoding, batch 1, seed 42. The design is frozen in `protocol.md`; Addendum 1 puts all five judges on one runner and setup, Addendum 2 fixes the analysis before any metric, Addendum 3 takes the Qwen3-VL-8B grid from two 24 GB GPU slices, and Addendum 4 adds the corrected Dorn-Java labels.

## Files

| Path | Content |
|---|---|
| `protocol.md` | frozen design with Addenda 1-4 |
| `raw_qwen/`, `raw_gemma4/`, `raw_internvl3_5/`, `raw_gemma/` | raw calls and manifests of Qwen2.5-VL-7B, Gemma4-12B, InternVL3.5-8B and Gemma-3-12B (one 48 GB GPU slice each) |
| `../20261219_qwen3_24gb/raw/` | raw calls of Qwen3-VL-8B, read by the analysis |
| `code/model_job.sh` | runs the 17 call files for one judge in queue order; resumable |
| `code/e7b_analyze.py` | validation, S/E/D per condition, change against the baseline rendering, replication checks |
| `code/e7b_independent_check.py` | recomputation that shares no code with the analysis |
| `code/analyze_job.sh` | analysis, flip tables (`../20261217_main/code/e7_flips.py`, lenient and strict parser), independent check |
| `code/e7b_tables.py` | formats `analysis/` as `report/tables.md` and `report/tables.tex` |
| `code/dornfix/` | the same scripts reading `labels_dorn_corrected/`, and `compare_identity.py` |
| `analysis/`, `analysis_dornfix/`, `analysis_dornfix_original/`, `report/`, `report_dornfix/`, `report_dornfix_original/` | generated outputs |
| `logs/addendum4_dornfix.sha256` | hashes of protocol and code at Addendum 4 |

`analysis_dornfix/` and `report_dornfix/` use the corrected human labels (`labels_dorn_corrected/`; 62 Java pairs drop out, 2,938 remain) and are the analysis reported in the paper. The `_dornfix_original` folders repeat it with the original labels; `compare_identity.py` checks that every value equals `analysis/` and `report/`.

## Rerun

From the package root (CPU; `M` lists the five judges):

```bash
P=E7_rq2_fullgrid_gemma4/runs/20261217_other_models; M="qwen gemma4 internvl3_5 gemma qwen3"
bash $P/code/analyze_job.sh $M                              # prints E7B_JOB_OK
python3 $P/code/e7b_tables.py
bash $P/code/dornfix/analyze_job_dornfix.sh original $M    # prints E7B_DORNFIX_JOB_OK
python3 $P/code/dornfix/compare_identity.py $P/analysis $P/analysis_dornfix_original $P/report $P/report_dornfix_original   # prints IDENTITY_OK
bash $P/code/dornfix/analyze_job_dornfix.sh corrected $M   # prints E7B_DORNFIX_JOB_OK
```

Model calls (GPU): `bash $P/code/model_job.sh <qwen|gemma4|internvl3_5|gemma>`; Qwen3-VL-8B runs from `../20261219_qwen3_24gb/` (see its README). The calls need the rendered images (`images/rq2_rendering_grid/`), which are not shipped because they show benchmark code.

## Notes

- Qwen3-VL-8B ran on two 24 GB GPU slices instead of one 48 GB slice (Addendum 3); all contrasts are within judge.
