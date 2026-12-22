# Replication package

Code, model outputs and analysis outputs of the experiments on vision-language models (VLMs) that judge the
readability of code shown as an image. Every analysis runs on a CPU from the files in this package.

## 1. Unpack the large files and restore the benchmark code and ratings (required first, about 2 minutes)

The snippets and the reader ratings of the benchmarks (Buse and Weimer; Dorn; Scalabrino et al.) are not redistributed.
Files that contain benchmark code (prompts of the source-code conditions, transcriptions of code images, the `raw_code`
column of the snippet tables) store it as references into the snippets. Cells with a mean rating, a standardised score or the
score difference of a pair hold a reference such as `<r:z:rq0_0000>` (standardised score of snippet `rq0_0000`). One command
downloads the three archives from the site that hosts them, checks their SHA-256, rebuilds 660 snippets (552 of the main
experiments and 108 further Java snippets of E15) and their ratings, and writes every such file back, byte for byte:

```bash
bash benchmarks/fetch_benchmarks.sh        # needs curl and Python 3; ends with RATINGS_OK and RESTORE_OK
```

Run it before any analysis: until then the analyses find references where they expect numbers.

The command first unpacks the 228 files above 8 MB (mostly raw model outputs), which are shipped gzip-compressed as
`large_files/<path>.gz`, and writes each one to `<path>`. `LARGE_FILES.csv` gives the size and SHA-256 of each file before
and after compression; the unpacked package takes about 5 GB. To unpack without a download, run
`python3 unpack_large_files.py`; with `check` it reports the state of these files. Everywhere else in the package, paths
name the unpacked files, so a raw file that is missing from its folder is in `large_files/`.

`benchmark_text/RESTORE_MANIFEST.csv` lists the restored files with the SHA-256 of the shipped and of the restored
version; `python3 benchmark_text/bench_text.py check .` reports their state. `benchmark_ratings/RESTORE_RATINGS.csv` does the
same for the 65 files with ratings (`python3 benchmark_ratings/ratings.py check .`). `benchmark_ratings/README.md` describes how each
value is computed from the archives and how to rebuild the ratings alone.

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
| `E10_glyph_vs_layout/` | E10: glyph cues vs. layout cues; the same screens with every character masked or shuffled within its line, two judges |
| `E12_brown_comparisons/` | E12: agreement with the individual comparative judgements of Brown et al. (`20261218_main`: Qwen2.5-VL-7B, InternVL3.5-8B; `20261219_three_models`: Gemma4-12B, Gemma-3-12B, Qwen3-VL-8B, and the five-judge table) |
| `E13_frontier_api/` | E13: three API models on 883 pairs under six conditions |
| `E14_cpu_reanalyses/` | E14: reanalyses of existing outputs (noise floors, margin strata, cue references, tie rule, and others; CPU only) |
| `E15_supplement/` | E15: repeated identical requests, prompt wording × width, Java results with all supplied snippets, and recounts of agreement, coverage, rater split-half and width reversals |
| `E16_scoring_rules/` | E16: four rules for tied and missing scores applied to E10, E1 and E3, and a second count of four main results from the raw outputs |
| `E17_order_rule_sensitivity/` | E17: display reversals under other decision rules (score cut, averaged score), and deferral by human rating difference |
| `E20_row_gain_controls/` | E20: whether the row-gain effect of a narrower canvas (E15) also appears for changes that keep the rows, and among pairs with a similar score difference |
| `E21_text_layout/` | E21: source text sent in the layout of the image request, compared with the text and image requests of E1 (883 pairs, five judges) |
| `E22_transcript_forest/` | E22: the source forest of RQ3a applied to the transcripts of E3; replaces the forest values of the E3 folders |
| `E23_api_and_open_models/` | E23: outcomes changed and reversed by text against image, width, blur and label swap, for the three API models and the five open judges on the same 883 pairs |
| `E24_additional_tables/` | E24: deferral and yield of the layout-matched text request, overlap of the forest's and the judges' decisions, deferral by prompt wording |
| `RQ3a_source_forest/` | RQ3a: forest trained on 27 source features compared with the image judges at equal coverage; folds, pair predictions, intervals and sensitivity to seeds and versions |
| `input_pipeline_audit/` | what each model's image processor passes to the model (CPU only, no model call) |
| `E2_E6/common/` | shared runner (`run_calls.py`) and statistics (`stats.py`: bootstrap over snippet source groups) |
| `labels_dorn_corrected/` | the human reference labels used by every analysis (see its README) |
| `original_archive/` | files of the original runs of RQ1–RQ3 that the experiments read (model outputs, pair files, baselines, prompts, scripts, and the renderer of the code images) |
| `results/dorn_java_realign/tables/` | tables of the Dorn-Java label realignment, read by E3, E8 and E9 |
| `results/*/code/`, `experiments/rq0_viability/scripts/` | original inference scripts whose prompt and model-loading functions the E1 runner reuses |
| `large_files/` | the files above 8 MB, compressed (section 1) |
| `benchmarks/`, `benchmark_text/`, `benchmark_ratings/` | download and restore scripts (section 1) |

A run folder (`runs/<date>_<name>/`) holds `protocol.md`, written and hashed before the model calls (later changes are
in `protocol_amendment_*.md`), `README.md`, `code/`, `raw/` (one JSON line per model call, with a manifest of model
revision, package versions and GPU) and the analysis folders. Folders ending in `_dornfix` hold the analysis with the
corrected human labels, which is the one reported in the paper; `_dornfix_original` repeats it with the uncorrected
labels, and its job checks that every value equals the plain analysis folder.

`MANIFEST.csv` gives the SHA-256 of every file as shipped (compressed files: of the `.gz` file). Absolute paths of the machine the study ran on were replaced by paths
relative to the package. Where this changed a file that a frozen hash list or a SHA-256 check in the code names, the
list or check holds the hash of the package copy; `HASH_LIST_CHANGES.csv` gives the original hash and the reason.
Records of the original runs (for example `*.manifest.json`, `frozen.json`, `FROZEN*.json`, `config_snapshot.json`,
`E1_text_vs_image/results/manifests/`) keep the SHA-256 of the code and call files as they were run, so some of these
values differ from the package copies. In E12 two scripts compare such a value with a calls file whose image paths were
made relative, and stop with an assertion in the package: `e12_freeze.py` and `e12_prepare_bfirst.py`. The files they
wrote are shipped (`raw/FROZEN*.json`, `calls/`).

## 3. Recompute the analyses (CPU)

Python 3.13 with the versions in `requirements-analysis.txt` (`pip install -r requirements-analysis.txt`). The shipped results were made with a numpy that uses MKL; numpy from pip uses OpenBLAS, so a rerun can differ from the shipped files in the last digits (about 1e-14). E3 also needs the tokenizer of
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
| `bash E2_E6/E3/runs/20261216_main/code/dornfix/dornfix_rf_job.sh` | E3, forest baseline refit | 90 min, or 10 min on one hardware thread (below) |
| `bash E2_E6/E3/runs/20261219_gemma4/code/post/run_all_job.sh` (refuses to overwrite; see the run's README) | E3, Gemma4-12B, with the forest refit | 1 h or more |
| `bash E2_E6/E3/runs/20261220_qwen3/code/post/run_all_job.sh` (same) | E3, Qwen3-VL-8B, with the forest refit | 1 h or more |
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
| `bash E10_glyph_vs_layout/runs/20261219_main/code/dornfix/dornfix_all_job.sh` | E10 `analysis_dornfix/`, `analysis_dornfix_original/` | 1 min |
| `bash E13_frontier_api/runs/20261219_api3/code/analyze_job.sh all` | E13 | < 1 min |
| `bash E14_cpu_reanalyses/runs/20261220_main/code/run_all.sh` | E14, all 14 reanalyses and their checks; A12, A13 and their two checks need the E12 data (last rows) | 15 min |
| `bash E14_cpu_reanalyses/runs/20261221_reduction/code/job.sh`, then `job_extra.sh` in the same folder | E14, five-judge tables | 1 min |
| `bash E15_supplement/runs/20261221_main/code/run_all.sh` | E15, all supplementary analyses and their recounts | 15 min |
| `bash E16_scoring_rules/runs/20261222_main/code/run_all.sh` | E16 | 1 min |
| `bash E17_order_rule_sensitivity/runs/20261222_main/code/run_all.sh` | E17 | < 1 min |
| `bash E20_row_gain_controls/runs/20261222_main/code/run_all.sh` | E20 | 1 min |
| `bash E21_text_layout/runs/20261222_main/code/run_all.sh` | E21 | < 1 min |
| `bash E22_transcript_forest/runs/20261222_main/code/run_all.sh` | E22 | 2 min |
| `bash E23_api_and_open_models/runs/20261222_main/code/run_all.sh` | E23 | 1 min |
| `bash E24_additional_tables/runs/20261222_main/code/run_all.sh` | E24 | < 1 min |
| `bash RQ3a_source_forest/runs/20261222_main/run_all.sh` | RQ3a, source forest | 2 min |
| see `E12_brown_comparisons/runs/20261218_main/README.md` (downloads the OSF data first) | E12 | 1 min |
| see `E12_brown_comparisons/runs/20261219_three_models/README.md` (after the main run's data step) | E12, three more judges and five-judge table | 1 min |

The E3 forests predict one snippet per call, where starting threads takes most of the time: the three E3 jobs with a forest refit
run faster on one hardware thread (`taskset -c 0 bash <script>`: 10 to 15 minutes each).

Each script writes into the shipped folders, so `git status` in a clone, or `MANIFEST.csv`, shows any difference
(for the unpacked large files: `python3 unpack_large_files.py check`).
We ran these commands in fresh copies of the package and compared the output with the shipped files. The result tables
were the same. The differences were limited to

- records of the run itself: time stamps, durations, paths and the file lists in the E9 `identity_comparison.*` files;
- the last floating-point digits (at most 3e-15) of the E3 forest refit and of the columns computed from it.

Two parts need files that are not shipped. In E14, the steps A12 and A13 and their two checks read
`analysis/pair_outcomes.csv` of the E12 runs. Without it `run_all.sh` reports these four steps as failed, ends with
`E14_RUN_ALL_FAIL` and leaves their shipped tables as they are. In the E14 five-judge tables, one file list of four
rendered images is kept as shipped. Figures are regenerated by the analysis scripts and are not shipped.

E12 needs the data of OSF project cyudn, which carries no licence and is therefore not included; its README gives the
download command.

## 4. Rerun the model calls

Each run folder's `README.md` gives the inference commands and `protocol.md` the frozen settings. Open models ran in
bf16 with greedy decoding on one slice (48 GB, or 24 GB where the protocol says so) of an NVIDIA RTX PRO 6000
Blackwell GPU per job; interrupted runs resume where they stopped. The calls read rendered code images, which are not
included because they show the benchmark code. The renderer and its font are in `original_archive/code/01_rendering/`;
`original_archive/data/render_metadata/` lists the settings and the SHA-256 of every image, and the E15 script
`j_candidates.py` shows how the renderer is called. The prompt P0 and the three other wordings (P1–P3) are in
`original_archive/config/prompts/`. `original_archive/` also holds the pair files and the original scripts, and
`E1_text_vs_image/inputs/verify_inputs.py` checks the archive files against the input hash lists. E13 calls the
Anthropic and OpenAI APIs (`setup/set_keys.sh` stores the keys); its main run cost USD 118.

## 5. Licences and third-party data

Source code: MIT (`LICENSE`). Data, model outputs, analysis outputs and documentation produced for the study:
CC BY 4.0 (`LICENSE-DATA`). Third-party material keeps its original terms:

- Buse and Weimer; Dorn; Scalabrino et al.: neither the snippet code nor the reader ratings are redistributed, because we
  found no licence or terms of use for them; section 1 restores both from the archives. The package does contain what the study derived
  from the ratings: which snippet of a pair is rated higher, the difficulty stratum of a pair, class labels, and the
  correctness of model choices.
- Brown et al. (OSF project cyudn): not redistributed (no licence); E12 downloads it. The E12 result tables from which individual
  choices could be read or computed are left out as well; the E12 analysis writes them.
- `original_archive/data/features_and_baseline_predictions/python_cuda/`: the rows of one further Java study in
  `source_features_27.csv` and `oof_predictions.csv` are left out; no analysis in this package reads them.
- `original_archive/code/01_rendering/fonts/DejaVuSansMono.ttf`: DejaVu font licence (`LICENSE_DEJAVU` next to it).
