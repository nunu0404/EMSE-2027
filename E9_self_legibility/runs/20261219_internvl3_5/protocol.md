# E9 extension: transcription accuracy of InternVL3.5-8B (protocol, written 2026-12-19 before any call of this run)

Why: the paper replaces InternVL3-8B by InternVL3.5-8B (decision of 2026-12-18), and the E9 main run
(`../20261218_main`) covers InternVL3-8B and Gemma4-12B only.
Status: exploratory control, like the E9 main run (chosen after the blur results were seen).

Everything is as in `../20261218_main/protocol.md` (question, units, images, prompt, scoring, intervals, link to
verdicts, reported tables), except the points below.

## Differences from the E9 main run
1. **Model and input pipeline:** `OpenGVLab/InternVL3_5-8B-HF` @ 741a7d03… through the shared runner
   `E2_E6/common/run_calls.py`, the same runner, environment and processor that produced InternVL3.5's verdicts in the
   E7 five-model grid. The HF processor splits each image into 448-px tiles plus a thumbnail (dynamic tiling, aspect
   kept); the whole image is seen (no centre crop). Message `[prompt][image]` in one user turn. BF16, greedy, batch 1,
   seed 42.
2. **Pre-processing check (done, job 653):** each of the 60 pilot images gets the same pixel tensor alone, as first and
   as second image of a pair: 60/60 and 60/60 (5–13 tiles per image).
   `audit/internvl3_5_single_vs_pair_preprocessing.json`. A transcript therefore sees the same input as that image
   inside a pairwise verdict call.
3. **Calls:** `calls/main_internvl3_5.jsonl` (2,208 = 552 snippets × baseline, σ 1, 2, 4) and
   `calls/pilot_internvl3_5.jsonl` (60 = the same 15 snippets × 4 screens as the E9 main pilot). The content of every
   call (prompt, image path, sha256, max_new_tokens, no verdict extraction) is identical to the Gemma4 call with the same
   id in `../20261218_main/calls/main_gemma4.jsonl` (checked: 2,208/2,208).
4. **Generation limit:** 2,048 new tokens, fixed now, before the pilot, so that all three E9 models use the same limit
   (the pilot rule of the main protocol section 6 is not applied). Outputs that reach 2,048 tokens without EOS are
   counted as truncated.
5. **Pilot:** run first in the same GPU job; its gate checks only that all 60 calls were written. It measures time and
   is not analysed. Then the main run starts in the same job (`code/run_job.sh`, resumable, up to 6 restarts).
6. **Verdicts linked:** InternVL3.5-8B's own verdicts from the E7 five-model grid
   (`E7_rq2_fullgrid_gemma4/runs/20261217_other_models/raw_internvl3_5`, conditions baseline
   `monokai_dark__fs20__wrap80__lnon` and `gaussian_sigma_1/2/4`), lenient parser (= archive parser, as for the E9
   main models). The accepted / correct totals must equal the lenient rows of the E7 five-model analysis
   (`../../../E7_rq2_fullgrid_gemma4/runs/20261217_other_models/analysis/condition_metrics.csv`): 12 cells.
7. **Device:** one 48 GB Slurm slice; the job records the device. GPU slice size is not a factor
   of the experiment. The E9 main models ran on 24 GB slices.
8. **Analysis:** `code/e9x_analyze.py` and `code/e9x_independent_check.py`, copies of the E9 main scripts with only the
   changes above (marked `E9X`); tested on stand-in data (Gemma4 transcripts with Qwen2.5 grid verdicts) before any call:
   the pipeline ran end to end, totals 12/12, independent check 2,356 numbers equal. These test numbers are not results.
   Run after the E7 five-model analysis exists.

## Not done here
InternVL3.5-8B transcripts of other screens; Qwen2.5-VL-7B, Qwen3-VL-8B and Gemma-3-12B.
