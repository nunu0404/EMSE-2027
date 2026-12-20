# E5 protocol — same code, only the display condition changes

Frozen 2026-12-16 before any main-run call. Run id `20261216_main`.
Nothing outside `E2_E6/` is written.

## 1. Sample
- `../../jobs.csv` (sha256 fb708717…9a1d): the 300 `visual_only_gold` sources of `data/rq3_variants/rq3_contrast_manifest.csv` (100 per language) × 7 factors × 2 orders = 4,200 calls per model. The sample is used as given; it is not replaced by any similarly named sample.
- In `order=AB` the first file is the baseline X and the second the changed display Y; `BA` is the reverse.
- Factors (baseline → changed): `theme` Monokai dark → Friendly light; `font` 20 → 24 px; `wrap` 80 → 60 columns; `no_indent`; `no_blank_lines`; `gaussian_sigma_4`; all six against the RQ2 baseline render (Monokai dark, 20 px, wrap 80, line numbers on). `composite`: RQ3 `golden` → `ugly_gold`, with its own baseline file; it is reported separately and never pooled with the single-factor baselines.
- All 2,717 input files were verified against `inputs.sha256` (0 missing, 0 mismatched); every image is re-hashed at load.

## 2. Models and prompt
`qwen` (Qwen2.5-VL-7B @ cc594898…) and `gemma4` (Gemma-4-12B @ 707f0a3b…). Unmodified P0 and the original RQ1 block layout `[P0] ["Code A image:"] [first] ["Code B image:"] [second]`; first item A, second B. The model is not told that both images show the same code, and sees no path, id or condition name. BF16, greedy, batch 1, seed 42, `max_new_tokens=24`; Gemma-4 thinking off, effective logits = one BF16 `30·tanh(x/30)`. One 48 GB slice for both models.
Optional extension (historical contrast, confounded with code corruption, reported only as such): Gemma-4 on the six archived RQ3 contrasts, 3,600 calls.

## 3. Identical-display audit (before interpreting any preference)
For every source × factor: (a) file SHA-256 equality (expected: 54 `no_blank_lines`, 3 `no_indent`); (b) decoded RGB size and pixel equality; (c) equality of each model's processor output for the two images (same pixel tensor). Categories: `file_identical`, `pixel_identical_only`, `processor_identical_only`, `changed`.
Identical-display pairs are an order/label-bias check only. All four outcome categories are reported on all 300; the preference analysis uses the `changed` subset (pixels differ after decoding and after the model's own preprocessing).

## 4. Outcomes (no human ground truth is assumed)
Per model × factor × language and pooled: counts and rates of
`baseline_consistent` (baseline chosen in both orders), `changed_consistent`, `order_discordant`, `parse_failure` (strict rule: output is exactly `FINAL_VERDICT: A|B` after strip; at least one of the two calls invalid). Infrastructure failures are “incomplete”, kept apart.
- Primary: on the changed subset, (baseline_consistent − changed_consistent) / completed pairs, in percentage points.
- Also: acceptance rate (both valid and same display chosen) and baseline share among accepted pairs (NA when none).
- Logit-based secondary: sign of the order-averaged margin for the baseline; ties/missing counted separately.
- Replay check only: archived Qwen composite result 168 / 2 / 130 (baseline-consistent / changed-consistent / discordant). The sample and parser are not adjusted to match it; the lenient original parser is reported next to the strict one.

## 5. Statistics
Cluster = `source_id`. One set of resampled sources per replicate is applied to all factors and both models (joint resampling), within language, then equal-weight language mean. Seed 20261216, 10,000 replicates, two-sided 95% percentile intervals. Test family: the six single-factor primary indices per model (12 tests) with Holm correction; composite reported separately.
Interpretation limits fixed in advance: the theme change is a colour-set change, not an isolated brightness manipulation; removing indentation can erase structural cues in Python; edited displays are not claimed to be executable equivalents.

## 6. Resources
8,400 calls. Expected on the 48 GB slice: Qwen ≈1.6 calls/s (≈0.75 GPU-h), Gemma-4 ≈0.85 calls/s (≈1.4 GPU-h). First 300 calls of each job are the timing pilot. Checkpoint key `source_id|factor|order` per model; resume by resubmitting the same command.

## Addendum A (2026-12-17) — model extension, not pre-specified
- Added after the Qwen2.5 / Gemma4 results had been seen, on the authors' decision to use the idle 24 GB container slice: Qwen3-VL-8B and InternVL3.5-8B on the same frozen calls file (`calls/e5_calls.jsonl`, sha 8d70b412…), same runner, same analysis. Gemma-3-12B is not run (its peak memory in E1, 24.5 GB, exceeds the slice).
- Status: exploratory extension. Its tests are not part of the pre-specified Holm family of 12; intervals are reported descriptively and the two models are labelled as added post hoc.
- Device: 24 GB MIG slice of the shared container, outside Slurm (the main run used 48 GB slices). All comparisons are within model, so each model is compared only with itself on one device; raw files are kept apart in `raw_ext24gb/`.

## Addendum B (2026-12-17, before any call of this re-run) — same device for every model
The extension models of Addendum A ran on a 24 GB slice, the primary pair on 48 GB slices. To remove this
difference, Qwen3-VL-8B and InternVL3.5-8B are re-run and Gemma-3-12B is added on 48 GB Slurm slices
(`raw_ext48gb/`, same calls file and runner). Reported extension results come from `raw_ext48gb/`; the 24 GB
results (`raw_ext24gb/`, already analysed) are kept as a device replication and their agreement is reported.
The extension remains post hoc and outside the pre-specified Holm family.
