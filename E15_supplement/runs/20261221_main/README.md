# E15: supplementary analyses (run 20261221_main)

All analyses here are exploratory: they were designed after the results of E1–E14 were known. They use the corrected
human labels (`labels_dorn_corrected/`). Intervals are 95% percentile intervals of a bootstrap over snippet source
groups within language (10,000 draws, seed 20261221); a language mean weights Java, Python and CUDA equally.
`protocol.md` was written before the scripts and the model calls; `protocol_amendment_*.md` record details fixed later.

## Questions and folders

| Folder in `analysis/` | Question |
|---|---|
| `C1_agreement_coverage/` | Do a judge's text run and image run defer on the same pairs? How accurate is the averaged score at 25, 50, 75 and 100% coverage? |
| `C2_mean_bias/` | What happens to the order check when the mean label-position score, estimated without human labels on other snippets, is subtracted? |
| `C3_split_half/` | How do ties change the agreement between two halves of the raters? |
| `C4_row_gain/` | Do verdicts reverse at 60 columns when the snippet preferred at 80 columns gains more rows? |
| `C5_repro_spec/` | Renderer and image sizes, processor limits per judge, p formula and Holm family of every analysis |
| `G1_repeats_prompt_width/` | Does the same request give the same outcome again? Does the prompt wording change the sensitivity to width? |
| `J0_candidates/`, `J1_samples/`, `J2_java_selection/` | Do the Java results change when all 421 supplied Java snippets are used instead of the 313 of the main experiments? |
| `G2_recount/` | Recount of the G1 and Java results by a separately written script |

`calls/` holds the model inputs, `raw/` one JSON line per model call with a manifest (model revision, package versions,
GPU), `inputs/` the agreement and coverage tables that C1 reproduces and the list of the 883 pairs, `logs/` the
SHA-256 lists written before each step.

## Main results

Repeated requests (883 pairs, 80 columns, new process and new call order, same GPU slice size): 0 of 883 pair outcomes
changed for all five judges with the unmodified prompt P0, and for Qwen2.5-VL-7B and Gemma4-12B with the short prompt P1.
Against an earlier run on another slice size, 3.4% (Qwen2.5), 6.2% (Gemma4) and 3.4% (InternVL3.5) of the outcomes
changed, so conditions should be compared within one slice size.

Prompt and width (single-line parser, % of pairs whose outcome changes from 80 to 60 columns):

| Judge | P0 | P1 | P1 − P0 |
|---|---|---|---|
| Qwen2.5-VL-7B | 23.5 [18.7, 28.5] | 24.2 [19.2, 29.5] | +0.6 [−6.2, 7.4], Holm p = 0.84 |
| Gemma4-12B | 30.1 [24.5, 36.2] | 27.6 [22.3, 33.1] | −2.5 [−8.6, 3.4], Holm p = 0.80 |

Java snippets (yield = accepted and equal to the human preference, image − text, percentage points):

| Judge | 421 snippets | 313 snippets | Difference |
|---|---|---|---|
| Qwen2.5-VL-7B | −9.4 [−14.3, −4.4] | −7.0 [−12.6, −1.6] | −2.3 [−6.2, 1.5], Holm p = 0.47 |
| Gemma4-12B | +4.5 [0.3, 8.8] | +4.8 [−0.1, 9.6] | −0.3 [−4.1, 3.5], Holm p = 0.89 |

The Java check was not run for the other three judges.

## Recompute (CPU, about 15 minutes with 8 cores)

```bash
bash benchmarks/fetch_benchmarks.sh                              # once per copy of the package
bash E15_supplement/runs/20261221_main/code/run_all.sh           # ends with E15_RUN_ALL_OK
```

`run_all.sh` writes into the shipped folders. Its first step (`java`) reads the benchmark archives, renders the Java
snippets with `original_archive/code/01_rendering/token_preserving_renderer.py`, checks that all 313 images of the main
experiments have the SHA-256 recorded in `original_archive/data/render_metadata/`, and stops otherwise. It was run
with the Pillow and Pygments versions of `requirements-analysis.txt`; other versions may draw other pixels.
After a rerun one value differs by design: `e1_runner_sha256` in `calls/java_frozen.json` is then the SHA-256 of the
packaged `e1_run.py` instead of the file as it was run.

Model calls (GPU, 24 GB): `bash E2_E6/common/run_job.sh <model> E15_supplement/runs/20261221_main/calls/<file>.jsonl
E15_supplement/runs/20261221_main/raw`. They need the rendered images; `g1_prepare.py`, which wrote the `g1_*` call
files, needs them too.

## Not shipped

These files hold ratings of single snippets or pairs, benchmark code, or images of it. The scripts write them again:

| File | Written by | SHA-256 |
|---|---|---|
| `analysis/C2_mean_bias/pair_level.csv` | `code/c2_bias.py` | `df9b801fb6a1e5ad92e2b18f596c19df45581cb33abc05495958195b039383c7` |
| `analysis/C3_split_half/c3_scalabrino_per_pair_exhaustive.csv` | `code/c3_split_half_ties.py` | `7622a7431a990d1617462400b0a3cd5e8b40b7bc59c90e430077c69ffb46a775` |
| `analysis/J0_candidates/java_new_sources.json` | `code/j_candidates.py` | `35f42c35c4549a07fc356ccb11b98c86bca3b05703853343519a8daf7b8c904a` |
| `analysis/J0_candidates/scoring_ONLY/java_ratings_eligible.csv` | `code/j_candidates.py` | `e7662ee24339d51d998a35676ecb944e9790c326549515cacdd143fb416fd467` |
| `analysis/J1_samples/scoring_ONLY/java_pairs_scoring.csv` | `code/j_samples.py` | `5dc0ba4094d47fed9ec1c64695f966765998773bc8d01df4dfd69dc79fe77929` |
| `images/java_new/*.png` (108 images) | `code/j_candidates.py` | `analysis/J0_candidates/candidates.csv` |
