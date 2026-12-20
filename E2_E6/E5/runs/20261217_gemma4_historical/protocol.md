# E5 optional extension — Gemma4 on the six archived RQ3 contrasts (frozen 2026-12-17 before any call)

- Purpose: replay the six historical RQ3 contrasts with Gemma4-12B. The contrasts mix code
  corruption with display changes; results are a **historical contrast only** and are never pooled with the E5
  main run or used for its tests.
- Sample: all 1,800 contrasts of `data/rq3_variants/rq3_contrast_manifest.csv` (300 bases × 6 contrasts), both
  orders, 3,600 calls. No exclusions. Images `images/rq3_variants/<variant>/<base>.png`, each verified against the
  sha256 in `rq3_render_metadata.csv` (1,200 images).
- Judge: google/gemma-4-12B-it @ 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7, BF16, greedy, batch 1, seed 42,
  max_new_tokens 24, unmodified P0, original image layout (prompt, `Code A image:`, image, `Code B image:`,
  image), order AB = (variant_i, variant_j), BA reversed, independent conversations. Contrast type and target
  are not in the call. Shared generic runner `common/run_calls.py` (equivalence with E1 verified on 48 GB).
- Outcome per contrast: target-consistent (archived `preference_target_variant` chosen in both orders),
  other-consistent, order-discordant, parse failure (strict one-line rule; never re-asked). Counts and rates per
  contrast type and language; net target preference = (target − other) / completed; bootstrap over bases
  (seed 20261216, 10,000 replicates, percentile intervals). Descriptive; no test family.
- Device: the 24 GB MIG slice of the shared container (outside Slurm), on the authors' decision of
  2026-12-17. This differs from the 48 GB slices of the E5 main run; logits are known to differ slightly between
  slice sizes (E1). Consistency check, not used for tuning: the `visual_only_gold` contrast uses the same image
  pairs as the E5 main-run `composite` factor run on 48 GB; agreement of verdicts is reported.
- Resume: finished call ids are skipped; the calls-file hash is pinned in the manifest.
