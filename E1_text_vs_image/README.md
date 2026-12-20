# E1: Text versus image input

E1 tests whether pairwise readability verdicts change when a judge reads the code as source text instead of as a rendered image. Five open judges (Qwen2.5-VL-7B, Qwen3-VL-8B, Gemma 3 12B, Gemma 4 12B, InternVL3.5-8B) judge the 9,000 pairs of the original archive (3,000 per language) in both orders (AB, BA), once as the archive's 80-column image and once as text with the same prompt (36,000 calls per judge, one environment). A replay of 60 archived image calls per judge (30 pairs, two orders) compares the new environment with the original archive. E1 has no protocol.md; the design is fixed by the job lists in `inputs/` and the template in `config/frozen_template.json`.

## Files
| Path | Content |
|---|---|
| `inputs/` | job lists, scoring key, input hashes; `prepare.py` writes the job lists, `check.py` validates them, `verify_inputs.py` checks the original-archive files against `inputs.sha256` |
| `config/` | text template, example prompts, the 30 replay pairs |
| `code/` | `e1_prepare.py` (template, replay pairs), `e1_run.py` (model calls), `e1_analyze.py`, `e1_replay_audit.py`, `e1_report.py`, `e1_independent_check.py`, `e1_strict_parser_sensitivity.py` |
| `code/dornfix/` | analysis copies that take a label folder, `run_dornfix.sh`, `compare_identity.py`, `DIFF.txt` |
| `jobs/` | `run_job.sh`, `submit_stage.sh` with the stage lists, `analyze_job.sh` |
| `results/raw/<model>/` | `text_{AB,BA}.jsonl`, `image_{AB,BA}.jsonl`, `image_replay*.jsonl` |
| `results/manifests/`, `results/environment/` | settings, hashes and GPU per call file; package versions |
| `results/`, `results_dornfix/`, `results_dornfix_original/` | analysis CSVs, `verification/`, `paper/*.tex`, `logs/` |

`results_dornfix/` holds the analysis with the corrected human labels (`labels_dorn_corrected/`), which is the analysis reported in the paper. `results_dornfix_original/` repeats it with the original labels; its `identity_test.log` checks that every value equals `results/`.

## Rerun
From the package root, CPU only, on the shipped calls:
```bash
bash E1_text_vs_image/jobs/analyze_job.sh                       # ANALYZE rc=0, REPLAY_AUDIT rc=0, REPORT rc=0
python3 E1_text_vs_image/code/e1_independent_check.py           # INDEPENDENT_CHECK PASS
python3 E1_text_vs_image/code/e1_strict_parser_sensitivity.py   # writes results/verification/
bash E1_text_vs_image/code/dornfix/run_dornfix.sh               # DORNFIX_JOB_EXIT ... fail=0
python3 E1_text_vs_image/code/dornfix/compare_identity.py > E1_text_vs_image/results_dornfix_original/identity_test.log  # IDENTITY_TEST PASS
```
Model calls (GPU): `bash E1_text_vs_image/jobs/run_job.sh <model> <text|image> <AB|BA> all` and `run_job.sh <model> replay`, or `jobs/submit_stage.sh jobs/stage2_full.txt`. They need the model weights in the local Hugging Face cache, the snippet table from `benchmarks/fetch_benchmarks.sh`, and, for image calls, the rendered images, which are not shipped because they show the benchmark code. Finished calls are skipped; a manifest mismatch stops the job.

## Notes
- All calls that enter an estimate ran on 48 GB of GPU memory; the manifests record the GPU of each call file.
- Gemma 4 calls add transformers 5.16.1, tokenizers 0.23.1 and safetensors 0.8.0 to the base environment (`results/environment/gemma4_overlay_packages.txt`).
- The Qwen2.5 text pilot ran with an earlier runner revision (manifests kept as `qwen_text_{AB,BA}.pilot_original.json`); the final runner rebuilds its 6,000 prompts with identical hashes.
- `image_replay_rep2_48gb.jsonl`, `image_replay_full96.jsonl` (Qwen2.5) and `image_replay_diag24gb.jsonl` (Qwen3) are replay diagnostics and enter no estimate.
