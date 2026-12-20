# E9 protocol — transcription accuracy of the judging VLM on the RQ2 blur images

Written 2026-12-18 before any E9 model call.
Status of this analysis: exploratory control, chosen after the blur results of the existing RQ2 data were seen.
Nothing outside `E9_self_legibility/` is written. The frozen package `original_archive/` is read only.

## 1. Question
Does the change in a model's pairwise verdicts under Gaussian blur go together with a change in how well the same
model can read the same images? Transcription and preference judging are different tasks; no causal claim is made, and
a transcript is not a measurement of what the model perceived during a pairwise call.

## 2. Units
- 552 snippets (Java 313, Python 119, CUDA 120) × 4 screens (baseline, Gaussian blur sigma 1, 2, 4 px) × 2 models
  = 4,416 transcriptions (`../../inputs/jobs.csv`; `sigma_px = 0` is the baseline).
- 3,000 RQ2 pairs (`../../inputs/pairs.csv`, identical to `original_archive/data/pairs/rq2_pairs_3000_seed42.csv`) × 4 screens
  × 2 models = 24,000 pair-condition keys, linked to the archived verdicts.

## 3. Images
The archived PNG files `original_archive/images/rq2_perturbation/{baseline,gaussian_sigma_1,gaussian_sigma_2,gaussian_sigma_4}/`
are used as they are. Every file is checked against the sha256 and the pixel size stored in
`original_archive/data/render_metadata/perturbation_render_metadata.csv`; nothing is re-rendered. The baseline files are
byte-identical to the grid baseline `monokai_dark__fs20__wrap80__lnon` (Monokai dark, 20 px, wrap 80, line numbers on).

## 4. Models and input pipeline (the pipelines of the archived RQ2 verdicts)
| | InternVL3-8B | Gemma4-12B |
|---|---|---|
| Model | `OpenGVLab/InternVL3-8B` @ 853e3a79… | `google/gemma-4-12B-it` @ 707f0a3b… |
| Code path | archived `DirectInternVLJudge` (imported, not copied) | shared runner `E2_E6/common/run_calls.py` (as E1–E7) |
| Image pre-processing | `CLIPImageProcessor` of the model repository: shortest edge → 448 px, **centre crop 448 × 448**, one tile per image, no dynamic tiling | Gemma4 processor (unchanged defaults) |
| Message | `<prompt>\n\nImage-1: <image>` (the single-image form of the archived class) | `[prompt][image]` in one user turn, thinking off |
| Decoding | BF16, greedy, batch 1, seed 42, independent conversation per image | same |

Known before the run and to be reported with the results: the InternVL3-8B pipeline of the archived verdicts crops
every image to a centred square. An image that is not square is therefore only partly visible to this model
(share of the image area kept = short side / long side; computed per image from the stored sizes). The transcription
uses the same pre-processing on purpose, so that it describes the input of the archived verdicts.

Checks on the input: (a) for InternVL3-8B the tile of an image is compared alone, as first and as second image of a pair;
(b) for Gemma4 the per-image pixel tensor of a single-image call is compared with the tensor of the same image inside
a pair call (processor only, sample of the pilot images). If an image is pre-processed differently depending on the
pair, the transcript is not read as a direct measure of the pairwise input, and this is stated.

Replay gate for InternVL3-8B: 60 archived pair calls (baseline and sigma 4, three languages, both orders) are re-run
through the archived adapter; agreement of verdicts with the archive is reported. It is not tuned.

## 5. Prompt (fixed)
"Transcribe the code exactly as displayed. Preserve case, punctuation, indentation and line breaks. Omit the line-number
gutter. Return only code, without Markdown or explanations."
The source text and the human ratings are not available to the runner (only ids, language and image metadata are read).

## 6. Pilot and generation limit
Per model 60 transcriptions: 5 snippets per language (drawn with `random.Random(20261218)`), each on all four screens,
with `max_new_tokens = 2048`. The pilot is used only to (i) check that the pipeline runs, (ii) measure time, and
(iii) fix the generation limit for the main run. Rule: the main-run limit is the smallest multiple of 256 that is at
least 1.5 × the longest pilot output that ended with EOS, with a minimum of 1,024; if any pilot output reaches 2,048
tokens without EOS, the limit stays 2,048 and such outputs are counted as truncated. The chosen value is written
into an amendment before the main run. Pilot outputs are not part of the results; the pilot snippets are run again in
the main run.

## 7. Recorded per transcription
Raw response (not stripped), end reason (EOS / length), generated and input token counts, latency, image hash, original
image size, hash and shape of the pixel tensor, model revision, prompt hash, settings, session and device.
A call that raises an error is retried once; if it fails again it is logged and stays missing. Empty responses and
truncated responses are kept and counted.

## 8. Scoring (after inference, `code/e9_analyze.py`)
- Token rule of `inputs/legibility.py` (`score`, loaded from that file): tokens =
  `[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\sA-Za-z_0-9]`; token multiset F1 between source and transcript.
- Primary outcome per model: token F1 at sigma 4 minus token F1 at baseline (paired over snippets).
- Also: character error rate (Levenshtein distance / source length; also with all whitespace removed), recall of
  identifier tokens and of operator/punctuation tokens. If a model wraps its answer in a Markdown fence, the primary
  score uses the response as returned; scores with the outer fence removed are given next to it.
- Empty response: F1 = 0 (CER = 1). Missing after retry: excluded from means, counted in the failure table.
- Truncated: scored as returned, counted separately.
- Uncertainty: same-source groups (whitespace-normalised code) resampled within language, 2,000 replicates, seed
  20261217, multinomial group weights as in `inputs/legibility.py`; equal-weight mean over the three languages;
  95% percentile intervals. No multiplicity correction; one primary contrast per model.

## 9. Link to the archived verdicts
- Verdicts: InternVL3-8B from `raw_inference/{grid,perturbation}/raw/OpenGV*full_20260721.jsonl`; Gemma4-12B from
  `reduced_grid_3models/gemma4/pair_level` (baseline, sigma 4) and `reduced_grid_extensions/blur12_extension/raw_calls`
  (sigma 1, 2). Baseline = grid condition `monokai_dark__fs20__wrap80__lnon`, as in `inputs/legibility.py`.
- A pair is `correct` (both orders valid, same snippet, equal to the human preference), `wrong` (accepted, not equal) or
  `deferred` (not accepted), with the archive parser.
- Per pair and screen: the lower of the two snippets' F1 and their mean F1.
- Reported: the 3 × 3 table of states baseline → sigma 4 (also → sigma 1, 2) with pair counts and the change of the
  lower and of the mean F1; the same by language and by length tercile (longer snippet of the pair, source tokens,
  terciles within language); separately the pairs accepted on both screens (same choice / reversed).
  Pair-level intervals use the product of the two end-point group weights.
- Checks: 4,416 transcript keys, 24,000 pair-condition keys, and the accepted and correct counts of the archive
  summaries for baseline and sigma 4 (and sigma 1, 2) must be restored exactly.

## 10. Resources
One 48 GB Slurm slice per model, the same device size as E1–E7. The pilot may run on a 24 GB
container slice (short test). Both runners resume by call id. Estimated 2–15 s per transcription.

## 11. Not done here
Qwen2.5-VL-7B (optional third model in the plan) is not part of this run. No new human ratings. No figure design.

## Amendment 1 (2026-12-18, after the pilot, before any main-run call)
- **Generation limit:** `max_new_tokens = 2048` for both models. In the pilot 9 of 60 InternVL3-8B outputs and 4 of 60
  Gemma4 outputs reached 2,048 tokens without EOS (repetition); by the rule of section 6 the limit stays 2,048 and such
  outputs are counted as truncated. Longest pilot output that ended with EOS: 1,705 (InternVL3-8B), 1,226 (Gemma4).
- **Device (change to section 10):** both models run on a 24 GB container slice (RTX PRO 6000 Blackwell, MIG 1g.24gb),
  one slice per model, not on 48 GB Slurm slices. Reason: the two Slurm GPUs available to the authors are occupied by the RQ2 full-grid
  jobs for about ten more hours and transcription is slow (pilot: 25 s per image for InternVL3-8B, 37 s for Gemma4).
  The pilot showed that Gemma4 fits (peak 23.2 GB, no error at 2,048 tokens). Both E9 models use the same device size.
  E9 is compared only within E9 and with the archived verdicts, which were produced on other hardware anyway.
- **Replay gate (InternVL3-8B, archived adapter, 60 archived pair calls):** same verdict in 50; the 10 differing calls all
  had an archived |logit margin| ≤ 0.375 (median of the 60: 0.625); largest margin difference 1.5. Read as near-tie flips
  between environments, not as a different input pipeline. Reported with the results.
- **Pre-processing check:** an image gets the same pixel tensor alone, as first and as second image of a pair:
  InternVL3-8B 60/60 (pilot gate), Gemma4 60/60 (`audit/gemma4_single_vs_pair_preprocessing.json`). Gemma4 represents a
  1028 × 713 image with 260 image tokens.
- **Loader fix:** transformers 5.9 does not copy `configuration_intern_vit.py` of the model repository into its
  dynamic-module cache when loading from a local snapshot; the runner copies the file from the snapshot (hash logged).
  No model code is changed. A run-local module cache (`hf_modules/`) is used.
- Both pilot models wrapped their answers in a Markdown fence although the prompt forbids it; handled as planned in
  section 8 (scored as returned; fence-removed scores next to it).
