# E3 protocol — direct image judging vs. transcribe-then-judge: quality and cost

Frozen 2026-12-16 before any main-run call. Run id `20261216_main`.
Nothing outside `E2_E6/` is written.

## 1. Sample and routes
- `../../jobs.csv`: the 900 E2 pairs (3 languages × 3 rating-gap strata × 100), 504 unique snippets, both orders, six routes = 10,800 judge rows per repeat; 3 repeats = 32,400 judge calls.
- Images: `../../images.csv`, the RQ1 main-run render (Monokai dark, 20 px, wrap 80, line numbers on), verified against `inputs.sha256`. Note: the archived OCR runs of the preliminary study used the older wrap-60 renders; all transcripts here are made anew from the wrap-80 images.
- One model for every route: Qwen/Qwen2.5-VL-7B-Instruct @ cc594898… (BF16, greedy, batch 1, seed 42, judge `max_new_tokens=24`), loaded through the original RQ1 code path.

| route | input to the judge | how the text is obtained |
|---|---|---|
| `image` | two PNGs, unmodified P0, original RQ1 block layout | — |
| `source` | text template | `raw_code` (only `rq0_id`, `raw_code` are read) |
| `rapid` | text template | `rapidocr_onnxruntime` 1.2.3, `RapidOCR()` defaults, called with the file path, CPU |
| `easy` | text template | EasyOCR 1.7.2, `Reader(["en"], gpu=False)`, `readtext(path, detail=1, paragraph=False)`, CPU, 8 torch threads |
| `easy_pre` | text template | as `easy` on the pre-processed image: grayscale → `autocontrast` → invert if mean < 128 → 2× LANCZOS → `SHARPEN` → RGB (original function imported from `code/04_ocr_pipelines/run_clean_multi_ocr_experiment.py`) |
| `self` | text template | the same Qwen model, one image per call, prompt “Transcribe only the visible code. Preserve indentation and line breaks. Omit gutter line numbers. Do not repair, explain, or add Markdown fences.” |

- OCR boxes → text with the original rule (`sort_ocr_chunks`, imported): one box per output line, sorted by (top y rounded to 10 px, left x), joined with newlines; indentation is not reconstructed and gutter line numbers are not removed. The EasyOCR weights are the archived `craft_mlt_25k.pth` / `english_g2.pth` (hashes in the manifest; downloads disabled).
- Text template for `source` and all four transcript routes: the frozen E1 text template (P0 with `Code A:` / `Code B:` bare-fenced blocks inserted before the output instruction; sha256 323a1f0c…). A transcript is never edited; one trailing newline is added only if absent. A transcript containing a fence is passed unchanged and the call is flagged.
- `self` transcription limit, fixed by rule before the run: `max_new_tokens = ceil(1.25 × max source length in Qwen tokens / 64) × 64` over the 504 snippets (value stored in the manifest). EOS, truncation (limit reached without EOS), empty output and engine errors are recorded per image. A truncated transcript is still judged (flagged); an empty or failed transcript makes the pair unjudgeable for that route: no judge call is made, the pair stays in the denominator and counts as not accepted, with the cause recorded.
- The scoring key (`scoring_ONLY.csv`) is opened only by the analysis scripts.

## 2. Timing design
- One process on one GPU, requested as a full 96 GB card, so that no other job shares the physical GPU; 8 CPU cores. OCR engines run on CPU as in the archived runs; the judge and `self` run on the GPU. The device actually received is logged. Because the card differs from the 48 GB slices used in E1/E2/E5, E3 numbers are compared only within E3.
- Warm-up: 30 judge calls (15 pairs) per route before any timed call; warm-up outputs and transcripts are discarded.
- 3 repeats. In each repeat the route order is shuffled (`random.Random(20261216 + repeat)`); within a route the 900 pairs run in file order, AB then BA, each an independent conversation.
- Transcript cache: inside one (repeat, route) each unique image is transcribed once, at its first use (cache miss), and reused for later pairs (cache hit). Nothing is reused across routes or repeats.
- Timers (`time.perf_counter`, wall clock) per pair: decode, preprocess, transcribe (misses only), assemble, cache look-up, prompt build, judge AB, judge BA, total; `torch.cuda.synchronize()` is called before each GPU timer stops. File writes are outside the timers. Per pair also process CPU time (`getrusage`, all threads). Per (repeat, route): wall time, CPU time, peak VRAM (allocated/reserved), peak RSS, mean GPU power from NVML sampled every 0.5 s when the device permits. Model load, engine initialisation and warm-up are reported separately.
- Cost: seconds per 1,000 pairs from the actual total wall time of each (repeat, route) with the cache as it occurred (504 transcriptions for 900 pairs); separately, a no-cache estimate = judge time + 2 × mean per-image transcription cost per pair. No monetary amount is given (no real unit price).
- If only one repeat finishes, results are labelled preliminary.

## 3. Source-feature forest (CPU, `code/e3_forest.py`)
- The archived predictor is refitted exactly: median imputer + `RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42)` on the 27 source features, target `human_score_z_within_dataset`; Java pooled 5-fold (`split_assignments.csv`, `pooled_stratified_5fold`, seed 42), Python and CUDA within-language 5-fold (fold column of `oof_predictions.csv`), training rows in the archived order. It is never retrained on transcripts. Reproduction check: predictions on the archived OCR features must equal the archived OCR-run predictions.
- Each held-out snippet is scored from its source features and from features extracted from each of the four transcripts (`extract_one`, called as in the archived OCR runs, i.e. with the default language argument; a language-aware extraction is reported as a sensitivity variant). Pair decision = sign of the score difference; ties are invalid. Leakage check: no test snippet, and no member of its duplicate/formatting group, is in its own training fold.
- Timed: feature extraction and prediction per snippet, per repeat; training time separately.

## 4. Outcomes
- Primary quality: K/N (accepted and correct over all 900 pairs; accepted = both orders valid under the strict one-line rule and same snippet chosen) per route, and the paired difference of each route from `image`, per language and equal-weight mean. Also V/N, K/V, K/N + (1 − V/N)/2, the order-averaged-logit accuracy (ties/missing never correct), and the causes of non-acceptance (order discordance, invalid output, unjudgeable transcript).
- Primary cost: wall time per pair including both orders (median, p95) and seconds per 1,000 pairs.
- Transcript quality against the source, per route and repeat: character edit distance / source length; the same after removing all whitespace; token error rate (edit distance over Qwen-tokenizer ids / source tokens); empty, truncated and failed counts. Relation between transcript error and verdict change relative to the `source` route (per-pair maximum CER in bins).
- Repeats: per-repeat values are listed; pair-level quality uses the mean over repeats per pair (the judge is deterministic, so repeats mainly inform timing). Repeated calls are never counted as independent samples.

## 5. Statistics
Cluster bootstrap as in E2: within language, whitespace-normalised source groups resampled, pair weight = product of the two end points' draw counts (once if both are in the same group), same weights for all routes, seed 20261216, 10,000 replicates, 95% percentile intervals; per-language and equal-weight mean. Test family: K/N difference from `image` for the five other judge routes (Holm). Timing is descriptive.

## 6. Resources and checkpoints
- Expected per repeat: judge ≈ 0.9 GPU-h (1,800 image calls + 9,000 text calls), `self` transcription 504 images ≈ 0.3–2 GPU-h, OCR on CPU ≈ 1–1.5 h → about 2.5–4.5 h per repeat, 8–13 h in total. A 40-pair pilot (`pilots/p1`) re-estimates this before the main run.
- Checkpoint key (repeat, route, pair) in `raw/pair_calls.jsonl`; transcripts in `raw/transcripts.jsonl`. On restart finished keys are skipped and the transcript cache of an unfinished (repeat, route) is restored from disk; such a route is flagged `resumed_route` and excluded from route-level wall-time totals.

## Amendment 1 (2026-12-16, after pilot `pilots/p1`, before any main-run call)
- Pilot p1 (40 pairs, 1 repeat, 48 GB slice, 8 CPU cores): `RapidOCR()` with library defaults started one onnxruntime thread per machine core (96) inside an 8-core Slurm allocation (132 `pthread_setaffinity_np failed` messages); median transcription 20.6 s per pair and the judge calls of that route were slowed as well (1.30/0.78 s against ≈0.3 s in the other text routes). This is an artefact of the allocation, not of the OCR engine.
- Change: the onnxruntime sessions of RapidOCR are created with `intra_op_num_threads = 8`, `inter_op_num_threads = 1` (the same 8-thread rule as EasyOCR). Models, detection/recognition options, input (file path) and line reassembly are unchanged. The decision used timing only; no verdict or accuracy number of the pilot was inspected for it.
- Pilot p1 is kept as it is and is not part of the results. Pilot `pilots/p2` repeats the 40 pairs for `rapid` to confirm the timing and to compare the transcripts with p1 (reported in the README).
- Observation from pilot p1, no change made: `rapid` returned an empty transcript for 10 of 61 images, all with height ≤ 125 px at width 1,028 px (width/height > 8). RapidOCR 1.2.3 skips text detection above its default `width_height_ratio: 8` and treats the image as one text line. The defaults are kept as frozen; such pairs stay in the denominator as unjudgeable with cause `empty transcript`.

## Amendment 2 (2026-12-16, after pilot p1, before any main-run call)
- Observation: in pilot p1 all 61 `self` transcripts were wrapped in a Markdown fence (```` ```java … ``` ````) although the transcription prompt forbids fences. As frozen, the primary `self` route passes the transcript unchanged into the fenced text template and flags the call (`fence_collision`); this stays the primary `self` result.
- Added sensitivity analysis, labelled as such and outside the Holm family: `self_strip` re-judges the same pairs with the same per-repeat `self` transcripts after one mechanical rule that does not use the source: if the first line starts with ```` ``` ```` it is removed, and if the last non-empty line is exactly ```` ``` ```` it is removed. Nothing else is changed. It is run as a separate pass after the main run (quality only; its cost equals the `self` route plus a negligible string operation). Transcript error rates for `self` are reported both for the raw transcript and after this rule.

## Amendment 3 (2026-12-17, before any main-run call)
- Device: the main run uses a 48 GB MIG slice of an RTX PRO 6000 Blackwell, not a full 96 GB GPU. Both full GPUs were occupied by other users' multi-day jobs with further full-GPU jobs queued; the change was decided by the authors on 2026-12-17 to keep the schedule. No main-run call had been made.
- Consequences, to be stated with the results: (i) the slice has dedicated memory and compute share, but the physical GPU is shared with other tenants' slices, so the timing condition is "dedicated slice", not "exclusive GPU"; (ii) NVML power is reported for the whole physical GPU and is therefore not attributed to this experiment (recorded, not reported as cost); (iii) verdict quality is unaffected in design: E1, E2 and E5 also ran on 48 GB slices. All routes and repeats run in one job on the same slice, so route comparisons remain within-device.
- If the scheduler restarts the job on another device, the affected (repeat, route) is flagged by the runner (`resumed_route`) and the device of every session is in `raw/manifest.json`.

## Amendment 4 (2026-12-17, before any Tesseract pair was judged) — additional OCR engine
- Reason: EasyOCR and RapidOCR are not the only engines that could read code. A third,
  widely used engine is added as a robustness check: Tesseract 5.5.5 (conda-forge build in `E3/env/tesseract`,
  `eng.traineddata` as shipped), called as `tesseract <image> stdout -l eng --psm 6 -c preserve_interword_spaces=1`
  with `OMP_THREAD_LIMIT=8`. The page-segmentation mode (single uniform block) and the space-preserving option are
  fixed here, before seeing any transcript quality or verdict on the experiment pairs, because they are the
  documented settings for keeping indentation; no other setting is tried.
- Implementation: `code/e3_run_tess.py` = `e3_run.py` plus the `tess` route (diff: the route list, the engine call,
  the manifest entry). Run separately after the main run into `raw_tess/` with `--routes tess,source`:
  same 900 pairs, 3 repeats, 30 warm-up calls, cache rule, judge and device class (48 GB slice, 8 cores).
  The `source` route is repeated in the same job only to check timing drift against the main run.
- Status in the analysis: post hoc route. It is reported next to the pre-specified routes but outside the Holm
  family of the five pre-specified contrasts; its quality contrast against `image` uses the image results of the
  main run (same pairs, deterministic judge), its timing is compared within its own job and through the repeated
  `source` route.
- One sample image was transcribed on the host to confirm that the binary runs (a degraded RQ3 image, not an
  experiment input).

## Addendum 5 (2026-12-17, written while repeat 3 of the main run was still running; no inference involved)
— legibility data set, kept separate from the E3 analysis
Added by the authors for a later legibility analysis. Nothing in the running experiment is changed and
no finished inference is repeated. A separate script (`code/e3_legibility.py`) reads the raw files and writes
only to `legibility/` (main run), `legibility_tess/` (Tesseract run) or another directory given on the command line.

Preserved per image x route x repeat (`image_level.csv`, full texts in `transcripts_export.jsonl`):
image id, image path, image sha256 (from `E3/inputs.sha256`), language, route, repeat, complete transcript text and
its sha256, status (ok / empty / truncated / engine_error), empty-response flag, truncation flag, generated tokens,
input and image tokens (VLM route), OCR box count and mean confidence (OCR routes), per-image times
(decode, preprocess, transcribe, assemble; measured once per image and repeat, at the first use).
`config_snapshot.json` holds model id and revision, transcription prompt, judging prompt hash, decoding
configuration, transcription token limit, OCR package versions and model hashes, code hashes.

Metrics, all against the raw source text of the snippet (the image shows this text with line numbers, tabs as four
spaces and soft wrapping at 80 columns):
- CER = Levenshtein(transcript, source) / len(source); also with all whitespace removed.
- Lexical tokens by one language-independent rule: identifier-like words `[A-Za-z_][A-Za-z0-9_]*`, numbers
  `\d+(\.\d+)?`, operators (longest match from a fixed list of multi-character operators, else any single
  non-space, non-word character). Words inside comments and strings count as words.
- Token F1 = F1 of the multiset overlap between transcript tokens and source tokens (precision and recall saved).
- Identifier recovery = multiset recall of identifier-like words (keywords included); additionally recall over the
  set of distinct identifier-like words. Operator recovery = multiset recall of operator tokens.
- Variants, each stored in its own columns: `raw` (primary); `nofence` (outer Markdown fence removed by the rule of
  Amendment 2; relevant for the VLM route); `nolinenum` (a leading integer at the start of a line removed;
  a heuristic for OCR output that includes the gutter). An empty transcript gets CER 1, recall 0, F1 0.
Summaries by route, language and repeat: mean and median of each metric, counts of empty and truncated transcripts.
