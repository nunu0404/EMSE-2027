# Original archive (inputs)

Files of the original RQ1–RQ3 runs of this study that the experiments in this package read. Only the files that an
analysis opens, or that an input hash list (`inputs.sha256`, `replay.sha256`) names, are included; the folder layout of
the original archive is kept so that paths in the code and in the hash lists stay valid.

| Folder | Content |
|---|---|
| `data/pairs/`, `data/snippets/` | the RQ1 and RQ2 pair files and the 552-snippet table with the original human ratings (benchmark code restored by `benchmarks/fetch_benchmarks.sh`; `snippet_source_groups.csv` holds the source-group ids used by the bootstrap) |
| `data/features_and_baseline_predictions/` | source features and out-of-fold predictions of the source-feature baselines |
| `data/rq3_variants/` | manifest of the RQ3 content-vs-appearance contrasts |
| `results/rq1_viability/` | RQ1 model outputs (`raw_inference/*/raw.jsonl`, effective logits, manifests) and pair-level results |
| `results/rq2_reliability/` | rendering-grid model outputs: full grid (2 judges), reduced grid (3 judges), two reduced-grid extensions (blur sigma 1/2, Friendly theme) |
| `results/rq3_content_vs_appearance/` | the RQ3 image-only run of Qwen2.5-VL-7B |
| `results/preliminary_study/` | OCR substitution baseline (frozen random forest) |
| `code/`, `config/` | the original inference, baseline and OCR scripts, the judging prompt (`config/prompts/prompt_B_readability_judge.txt`) and the run protocols |

Rendered code images (`images/`) are not included because they show the benchmark code.
`E1_text_vs_image/inputs/verify_inputs.py` checks the files here against the E1 input hash list.
