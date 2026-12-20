# E7 — Gemma4-12B on the full RQ2 rendering grid (protocol, frozen 2026-12-17 before any model call)

**Why.** The archived full rendering grid was run only with Qwen2.5-VL-7B and InternVL3-8B, while the most
order-consistent judge, Gemma4-12B, appears only in the reduced grid. Not one of the experiments planned first (E1–E6).

**What is fixed (identical to the archived full grid).**
- Pairs: `original_archive/data/pairs/rq2_pairs_3000_seed42.csv` (sha ce2fb868…), 1,000 per language, both orders.
- Images: the package images of the 12 grid conditions (3 themes x 2 font sizes x 2 wrap widths) and 5 perturbations
  (no indentation, no blank lines, blur sigma 1/2/4) on the baseline `monokai_dark__fs20__wrap80__lnon`.
  The perturbation "baseline" files are byte-identical to the grid baseline, so there are 17 distinct conditions.
  Each image is verified against the sha256 in the package render metadata (9,384 files).
- Prompt: unmodified P0 (sha 1eb486ba…); layout `[P0]["Code A image:"][image]["Code B image:"][image]`.
- Model: google/gemma-4-12B-it, revision 707f0a3b…, BF16, greedy, batch 1, seed 42, max_new_tokens 24, one
  conversation per order, no retry. Same generic runner as E2/E5 (`E2_E6/common/run_calls.py`), same Gemma4 overlay.
- Calls: 102,000 = 17 x 3,000 x 2, one frozen file per condition (`calls/frozen.json`, order in `calls/queue.txt`).

**Device.** 24 GB MIG slices of the shared container (outside Slurm). A worker on a slice takes the next unclaimed
condition from the queue (`code/worker.sh`), so one or two slices can serve the queue; all slices are the same size.
At freeze time slice 0 was partly occupied by another user (7 GB), so the run starts on slice 1 only.
The archive ran on a different device.

**Order of work.** The 7 conditions Gemma4 never ran come first; the 10 conditions already in the
archive (reduced grid + two extensions) follow and are re-run on the same device.

**Gate before the main run.** 200 calls of the archived baseline condition; verdict agreement with the archive is
recorded (bit-identical logits are not expected across devices).

**Analysis (decided now).**
- Parsers: strict (exact single line) primary for new numbers; the archive's lenient parser reported alongside so
  that numbers can be set next to the archived Qwen2.5-VL / InternVL3 grid.
- Per condition and language: rejection (S), conditional accuracy, effective accuracy (E), order-averaged logit
  accuracy (D, soft cap 30*tanh(x/30) once), A/A and B/B counts, invalid calls.
- Rendering sensitivity: fixed-order decision flips between conditions, reported separately for
  (i) changes the rubric does not mention (theme), (ii) changes of scale (font size), (iii) changes the rubric
  names (wrap width, indentation, blank lines), (iv) blur.
- Uncertainty: snippet-cluster bootstrap, seed 20261216, 10,000 replicates, 95% percentile; Holm within family.
- Agreement of the 10 re-run conditions with the archived Gemma4 calls (verdicts, per-condition S/E/D differences).
- If the run stops early, conditions that are complete are reported and the rest are listed as not done.

**Not done here.** No change to the manuscript, the package or archived results. No figure design.

## Addendum 1 (2026-12-17, before any flip rate was computed) — exact definition of the flip analysis
- Script `code/e7_flips.py`, applied identically to the archived full grid (Qwen2.5-VL-7B, InternVL3-8B; package file
  `results/rq2_reliability/full_grid_2models/A_B_PAIR_LEVEL.csv`, archive parser) and to every model of E7/E7b
  whose 17 conditions are complete (lenient parser = archive parser; strict parser as sensitivity).
- A contrast is two conditions that differ in exactly one factor. Groups:
  theme (12 contrasts: 3 theme pairs in each of the 4 font x wrap cells), font size (6), wrap width (6),
  indentation removed, blank lines removed, blur sigma 1, 2, 4 (each against the baseline rendering).
  "Anchored" variants use only contrasts that include the baseline rendering (theme 2, font 1, wrap 1), which makes
  them directly comparable with the five perturbations.
- Measures per group, language and model: (i) fixed-order flip rate = share of (pair, order) presentations with a
  different chosen snippet, among presentations parsed under both conditions, pooled over the group's contrasts and
  both orders; (ii) among pairs accepted (order-consistent) under both conditions, share with a different accepted
  snippet; (iii) share of pairs accepted under exactly one of the two conditions. Reference level: order
  disagreement within a condition (mean over the 12 grid conditions).
- Rubric mapping (P0 text): theme is not mentioned; font size is not mentioned (it changes scale only);
  wrap width, indentation and blank lines are named ("indentation consistency, spacing, line breaks, density");
  blur affects legibility.
- Contrasts of flip rates against the theme group (wrap − theme, indentation − theme, blank lines − theme,
  font − theme; anchored versions) with snippet-cluster bootstrap intervals (seed 20261216, 10,000 replicates),
  Holm within model over these four tests; equal-weight mean over languages.
