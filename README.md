# Replication package

Code, model outputs and analysis outputs of the experiments on vision-language models (VLMs) that judge the
readability of code shown as an image. Every analysis runs on a CPU from the files in this package.

## 1. Restore the benchmark code (required first, about 1 minute)

The benchmark snippets (Buse and Weimer; Dorn; Scalabrino et al.) are not redistributed. Files that contain benchmark
code (prompts of the source-code conditions, transcriptions of code images, the `raw_code` column of the snippet
tables) store it as references into the snippets. One command downloads the three archives from the publishers'
site, checks their SHA-256, rebuilds the 552 snippets and writes every such file back, byte for byte:

```bash
bash benchmarks/fetch_benchmarks.sh        # needs curl and Python 3; ends with RESTORE_OK
```

`benchmark_text/RESTORE_MANIFEST.csv` lists the restored files with the SHA-256 of the shipped and of the restored
version; `python3 benchmark_text/bench_text.py check .` reports their state.

## 2. Layout

| Folder | Content |
|---|---|
| `E1_text_vs_image/` | E1: one judge, the same pairs, shown as an image or as source text |
| `E2_E6/E2/` | E2: preference for the first or second position vs. for the letter A or B |
| `E2_E6/E3/` | E3: judging the image directly vs. transcribing it first (OCR engines, or the judge itself) |
| `E2_E6/E5/` | E5: the same code with a different display (theme, font size, wrapping, blur) |
| `E7_rq2_fullgrid_gemma4/` | E7: the full rendering grid (17 display conditions) for five judges, and decision flips by kind of display change |
| `E8_reanalysis_existing_data/` | E8: judges vs. source-feature baselines at equal coverage; baseline chosen on held-out pairs |
| `E9_self_legibility/` | E9: whether a judge can transcribe the image it judged |
| `E12_brown_comparisons/` | E12: agreement with the individual comparative judgements of Brown et al. (`20261218_main`: Qwen2.5-VL-7B, InternVL3.5-8B; `20261219_three_models`: Gemma4-12B, Gemma-3-12B, Qwen3-VL-8B, and the five-judge table) |
| `E13_frontier_api/` | E13: three API models on 883 pairs under six conditions |
| `E14_cpu_reanalyses/` | E14: reanalyses of existing outputs (noise floors, margin strata, cue references, tie rule, and others; CPU only) |
| `input_pipeline_audit/` | what each model's image processor passes to the model (CPU only, no model call) |
| `E2_E6/common/` | shared runner (`run_calls.py`) and statistics (`stats.py`: bootstrap over snippet source groups) |
| `labels_dorn_corrected/` | the human reference labels used by every analysis (see its README) |
| `original_archive/` | files of the original runs of RQ1–RQ3 that the experiments read (model outputs, pair files, baselines, prompts, scripts) |
| `results/dorn_java_realign/tables/` | tables of the Dorn-Java label realignment, read by E3, E8 and E9 |
| `results/*/code/`, `experiments/rq0_viability/scripts/` | original inference scripts whose prompt and model-loading functions the E1 runner reuses |
| `benchmarks/`, `benchmark_text/` | download and restore scripts (section 1) |

A run folder (`runs/<date>_<name>/`) holds `protocol.md`, written and hashed before the model calls (later changes are
in `protocol_amendment_*.md`), `README.md`, `code/`, `raw/` (one JSON line per model call, with a manifest of model
revision, package versions and GPU) and the analysis folders. Folders ending in `_dornfix` hold the analysis with the
corrected human labels, which is the one reported in the paper; `_dornfix_original` repeats it with the uncorrected
labels, and its job checks that every value equals the plain analysis folder.

`MANIFEST.csv` gives the SHA-256 of every file. Absolute paths of the machine the study ran on were replaced by paths
relative to the package. Where this changed a file that a frozen hash list or a SHA-256 check in the code names, the
list or check holds the hash of the package copy; `HASH_LIST_CHANGES.csv` gives the original hash and the reason.

## 3. Recompute the analyses (CPU)

Python 3.13 with the versions in `requirements-analysis.txt`. E3 also needs the tokenizer of
`Qwen/Qwen2.5-VL-7B-Instruct` (revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`) in the Hugging Face cache
(`HF_HOME`). Set `PYTHON` if the interpreter is not `python3`. Scripts find the package root from their own location
(or from `REPRO_ROOT`) and can be started from any folder.

| Command | Output | Time (8 cores) |
|---|---|---|
| `bash E1_text_vs_image/jobs/analyze_job.sh` | E1 `results/` | < 1 min |
| `bash E1_text_vs_image/code/dornfix/run_dornfix.sh both` | E1 `results_dornfix/`, `results_dornfix_original/` | 3 min |
| `bash E2_E6/E2/runs/20261216_main/code/dornfix/analyze_job.sh` | E2 | 1 min |
| `bash E2_E6/E2/runs/20261217_p0_unchanged/code/dornfix/analyze_job.sh` | E2, unmodified prompt | 1 min |
| `bash E2_E6/E3/runs/20261216_main/code/dornfix/dornfix_job.sh` | E3 | < 1 min |
| `bash E2_E6/E3/runs/20261216_main/code/dornfix/dornfix_rf_job.sh` | E3, forest baseline refit | 90 min |
| `bash E2_E6/E5/runs/20261216_main/code/analyze_job.sh` | E5 | < 1 min |
| `bash E2_E6/E5/runs/20261216_main/code/analyze_ext_job.sh` | E5, two further judges | < 1 min |
| `bash E2_E6/E5/runs/20261217_blur12/code/analyze_job.sh` | E5, blur sigma 1 and 2 | < 1 min |
| `python3 E2_E6/E5/runs/20261217_gemma4_historical/code/e5h_analyze.py` | E5, archived contrasts, Gemma4 | < 1 min |
| `bash E2_E6/E5/runs/20261217_historical_other_models/code/analyze_job.sh` | E5, archived contrasts, five judges | < 1 min |
| `bash E7_rq2_fullgrid_gemma4/runs/20261217_main/code/flips_job.sh E7_rq2_fullgrid_gemma4/runs/20261217_main/analysis/flips_archive --archive` | E7, flips in the archived grid | < 1 min |
| `bash E7_rq2_fullgrid_gemma4/runs/20261217_other_models/code/analyze_job.sh qwen gemma4 internvl3_5 gemma qwen3`, then `python3 E7_rq2_fullgrid_gemma4/runs/20261217_other_models/code/e7b_tables.py` | E7 `analysis/`, `report/` | 10 min |
| `bash E7_rq2_fullgrid_gemma4/runs/20261217_other_models/code/dornfix/analyze_job_dornfix.sh corrected qwen gemma4 internvl3_5 gemma qwen3` (and `original`) | E7 `analysis_dornfix/`, `report_dornfix/` | 2 min |
| `bash E8_reanalysis_existing_data/runs/20261217_main/code/dornfix/dornfix_job.sh` | E8 | 1 min |
| `bash E9_self_legibility/runs/20261218_main/code/dornfix/dornfix_job.sh` | E9 | 1 min |
| `bash E9_self_legibility/runs/20261219_internvl3_5/code/analysis_csvlimit_job.sh` | E9, InternVL3.5-8B | 1 min |
| `bash E13_frontier_api/runs/20261219_api3/code/analyze_job.sh all` | E13 | < 1 min |
| `bash E14_cpu_reanalyses/runs/20261220_main/code/run_all.sh` | E14, all 14 reanalyses and their checks | 15 min |
| see `E12_brown_comparisons/runs/20261218_main/README.md` (downloads the OSF data first) | E12 | 1 min |
| see `E12_brown_comparisons/runs/20261219_three_models/README.md` (after the main run's data step) | E12, three more judges and five-judge table | 1 min |

Each script writes into the shipped folders, so `git status` in a clone, or `MANIFEST.csv`, shows any difference.
Running every command above in a fresh copy of the package reproduced all shipped files byte for byte, except for
values that record the run itself: wall-clock columns and the last floating-point digits (at most 2e-15) of the E3
forest refit, the run timestamp in the E7 `validation.log` files, and the E9 `identity_comparison.*` files, which list
the files of their output folder. Figures are regenerated by the analysis scripts and are not shipped.

E12 needs the data of OSF project cyudn, which carries no licence and is therefore not included; its README gives the
download command.

## 4. Rerun the model calls

Each run folder's `README.md` gives the inference commands and `protocol.md` the frozen settings. Open models ran in
bf16 with greedy decoding on one slice (48 GB, or 24 GB where the protocol says so) of an NVIDIA RTX PRO 6000
Blackwell GPU per job; interrupted runs resume where they stopped. The calls read rendered code images, which are not
included because they show the benchmark code; `original_archive/` holds the pair files and the original scripts, and
`E1_text_vs_image/inputs/verify_inputs.py` checks the archive files against the input hash lists. E13 calls the
Anthropic and OpenAI APIs (`setup/set_keys.sh` stores the keys); its main run cost USD 118.

## 5. Licences and third-party data

Source code: MIT (`LICENSE`). Data, model outputs, analysis outputs and documentation produced for the study:
CC BY 4.0 (`LICENSE-DATA`). Third-party material keeps its original terms:

- Buse and Weimer; Dorn; Scalabrino et al.: the snippet code is not redistributed (section 1). The human ratings of
  these benchmarks are included, as published, in the label files.
- Brown et al. (OSF project cyudn): not redistributed (no licence); E12 downloads it.
