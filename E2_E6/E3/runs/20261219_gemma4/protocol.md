# E3 protocol — run `20261219_gemma4`: the E3 experiment with Gemma4-12B as the judge

Frozen 2026-12-19 (UTC) before any call of this run, to run RQ3 with Gemma4-12B as a second judge. This run repeats run `20261216_main` (Qwen2.5-VL-7B-Instruct)
with the judge model as the **only** change. Everything not named in section 2 is exactly as in
`../20261216_main/protocol.md`, including its amendments 1, 2 and 4 and addendum 5; that file is not edited.

## 1. What is identical to run 20261216_main
- Inputs: `../../jobs.csv` (900 pairs: 3 languages x 3 rating-gap strata x 100, 504 unique snippets, both orders),
  `../../images.csv` (RQ1 main render: Monokai dark, 20 px, wrap 80, line numbers on), verified against
  `../../inputs.sha256` by the runner before any call; `../../scoring_ONLY.csv` is opened only by the analysis.
- Routes: `image`, `source`, `rapid`, `easy`, `easy_pre`, `self` (main run) plus the post hoc routes `tess`
  (amendment 4, separate job into `raw_tess/` with the repeated `source` route) and `self_strip` (amendment 2,
  separate pass over the `self` transcripts). OCR engines, versions, weights, thread settings (8), the RapidOCR
  thread rule of amendment 1, the EasyOCR pre-processing, the Tesseract call and the line-reassembly rule are
  unchanged. The transcription prompt is unchanged.
- Prompts and decoding: P0 (sha256 1eb486ba…) for the image route; the frozen E1 text template (sha256 323a1f0c…)
  for the source and transcript routes; BF16, greedy, batch 1, seed 42, judge `max_new_tokens=24`; each order an
  independent conversation; fence collisions passed unchanged and flagged; unjudgeable-pair rule unchanged.
- Timing design: one process per job; 30 warm-up judge calls (15 pairs) per route, discarded; 3 repeats; route order
  per repeat shuffled with `random.Random(20261216 + repeat)`; pairs in file order, AB then BA; transcript cache
  only inside one (repeat, route); the same timers, `torch.cuda.synchronize()` points, CPU time, peak VRAM/RSS and
  NVML power records (power recorded, not reported as cost, as in amendment 3).
- Device class: a 48 GB MIG slice of an RTX PRO 6000 Blackwell with 8 CPU cores per job (amendment 3); all six
  main routes and all repeats in one job on one slice; the device of every session is stored in the manifest.
- Runner code: `code/e3_run.py`, `code/e3_run_tess.py`, `code/e3_self_strip.py` are copies of the files of
  `../20261216_main/code/`; `code/diff_vs_20261216_main.txt` lists every changed line (the model key passed to
  the E1 session and to the verdict-logit extraction, and the docstring). The shared code (`E2_E6/common/core.py`,
  the hash-pinned E1 runner and the original RQ1 adapters it imports) is unchanged.

## 2. What changes
- Judge (and, in the `self` route, transcriber): `google/gemma-4-12B-it` @ `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7`,
  loaded through the E1 code path with the library overlay `E1_text_vs_image/env/gemma4_tf5161`
  (transformers 5.16.1, tokenizers 0.23.1, safetensors 0.8.0), as in E1 and in every Gemma4 job of the shared
  runner `E2_E6/common/run_job.sh`.
  The overlay contains no OCR package.
- The one rule that depends on the model: the `self` transcription limit
  `max_new_tokens = ceil(1.25 x max source length in tokens / 64) x 64` over the 504 snippets is computed by the
  unchanged code with the tokenizer of the model that transcribes, i.e. Gemma4 here (Qwen2.5 run: 1,149 tokens ->
  1,472). The value is stored in the manifest and reported.
- Transcript quality keeps the measuring rules of the Qwen2.5 run, including the token error rate on the
  Qwen2.5 tokenizer (a fixed yardstick, not the judge's tokenizer), so the two runs use the same metric.

## 3. Execution
- Job 1 (`code/run_job.sh`): pilot `pilots/p1` (first 40 pairs, 1 repeat, six routes; as pilot p1 of the Qwen2.5
  run, not part of the results) -> technical gate `code/pilot_gate.py` -> main run into `raw/` -> `self_strip`
  pass. Job 2 (`code/run_tess_job.sh`): `--routes tess,source`, 3 repeats, into `raw_tess/`.
- Job 2 may run while job 1 is still running, on another 48 GB slice; its timing is compared within its own job through the
  repeated `source` route, as in amendment 4 (the Qwen2.5 Tesseract run also ran in its own job).
- Resume: the same command again; finished (repeat, route, pair) keys are skipped and the affected (repeat, route)
  is flagged `resumed_route` and left out of route-level wall-time totals (unchanged rule).
- Expected time (estimate, the pilot re-estimates it): Qwen2.5 needed 11.0 h (main), 1.3 h (Tesseract), 0.5 h
  (`self_strip`); Gemma4 judge calls ran at a similar rate in E7, transcription is expected to be slower:
  about 13–17 h for job 1 and 1.5–2 h for job 2.

## 4. Pilot gate (technical only)
The main run starts only if the pilot session is complete, has 240 rows (40 pairs x 6 routes) with unique keys,
no logged infrastructure error, and both outputs for every judgeable pair. No verdict, parse rate or accuracy of
the pilot is looked at for this decision. If the gate fails, the job stops and the cause is written to the log;
any change made afterwards is recorded as an amendment of this protocol before the main run.

## 5. Checks
- OCR transcripts (`rapid`, `easy`, `easy_pre`, `tess`) do not depend on the judge: for every (repeat, route, image)
  they are compared byte for byte with the Qwen2.5 run. Expected: identical. Any difference is reported with its
  count and is not corrected.
- `self` transcripts: empty, truncated (limit reached without EOS) and failed counts per repeat, as before.
- Model revision, library versions, device and token audit are taken from the manifests.

## 6. Analysis (fixed now, run after both jobs)
- The analysis chain of the Qwen2.5 run is run on this run's folder with the run directory as the only change:
  quality per route (N, V, K, V/N, K/V, K/N, K/N + (1 − V/N)/2, order-averaged-logit accuracy, causes of
  non-acceptance), the Holm family of the five pre-specified contrasts against `image`, the post hoc `tess` and
  `self_strip` routes outside that family, cost per route (median, p95 wall time per pair, seconds per 1,000 pairs,
  no-cache estimate), transcript quality, the source-feature forest on this run's transcripts (the forest itself is
  not refitted; its predictions from the source and from OCR transcripts must equal those of the Qwen2.5 run when
  the transcripts are identical), and the independent recount.
- Labels: the corrected labels (`labels_dorn_corrected/`) give the reported numbers, as for the Qwen2.5 run; the
  original labels are run as well and reported as the check, through the same dornfix chain.
- Statistics: cluster bootstrap as in E2/E3 (within language, whitespace-normalised source groups, seed 20261216,
  10,000 replicates, 95% percentile intervals; per language and equal-weight mean).
- Comparison with Qwen2.5 is descriptive: per route, the two judges' values side by side with their own intervals,
  and the paired difference (same 900 pairs, same bootstrap weights). No new test family is added.
- Every number is reported whatever its direction or significance.
