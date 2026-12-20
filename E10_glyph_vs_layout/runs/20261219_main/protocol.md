# E10: glyph cues versus layout cues (protocol, frozen 2026-12-19 before any judge call of this run)

Question: when a judge compares two code screenshots, how much of its verdict depends on the characters themselves
(words, identifiers, symbols) and how much on the layout (line lengths, indentation, blank lines, wrapping, density,
colour pattern)?

## Screens (all 552 RQ2 snippets; `code/e10_render.py`)
Renderer: the package renderer `original_archive/code/01_rendering/token_preserving_renderer.py` (sha256 a10adafe...) with the
RQ2 baseline settings (Monokai dark, DejaVu Sans Mono 20 px, wrap 80, line numbers on, tab 4, pad 10, line gap 6).
The renderer is not edited. A hook wraps its `tokenized_lines` (after tab expansion, before wrapping):
- **original**: the package baseline images `images/rq2_rendering_grid/monokai_dark__fs20__wrap80__lnon/` (the same
  files as in E7). Re-rendering through the hook with no change reproduces all 552 images byte for byte
  (`audit/render_checks.json`: identity_byte_identical 552), so the hook changes nothing else.
- **mask**: every non-whitespace character becomes U+25A0 (BLACK SQUARE; in DejaVu Sans Mono, advance 12 px = one
  grid cell). Whitespace cells, the colour of every cell, line numbers and canvas are unchanged.
- **shuffle**: within each logical source line, the non-whitespace characters are permuted with
  `random.Random("E10|<rq0_id>|<line index>")`. Whitespace stays in place and every cell position keeps its colour,
  so the colour pattern equals the original; the multiset of characters per line is preserved.
  91.9% of non-whitespace cells change; 160 of 10,145 lines with at least two distinct characters stay unchanged by
  chance (lines with one distinct character cannot change).
Automatic checks, all passed (`audit/render_checks.json`, n_failures 0; job 650): same layout record as the original
(width, height, source lines, visual rows, continuation rows, cell size); per line the same length, whitespace
positions and colours; shuffle keeps the character multiset; mask has only U+25A0; same image size as the package
image; line-number gutter pixel-identical to the package image; in the mask image a grid cell has ink exactly when
the source cell is non-whitespace. Image hashes: `audit/render_metadata.csv`, `images/inputs.sha256`.

## Judges and calls (`code/e10_prepare.py`, `calls/frozen.json`)
- Models: Qwen2.5-VL-7B (`qwen`) and Gemma4-12B (`gemma4`), the two core models of the paper. Pinned revisions as in
  E7. Shared runner `E2_E6/common/run_calls.py` via `run_job.sh`, unchanged; same environment as E7 (miniconda
  python 3.13, torch 2.11.0+cu130; Gemma4 with the E1 transformers overlay). BF16, greedy, batch 1, seed 42,
  max_new_tokens 24, prompt P0 unchanged (sha256 1eb486ba...), no retry and no re-asking.
- Pairs: the 3,000 RQ2 pairs (`data/pairs/rq2_pairs_3000_seed42.csv`), both orders, every screen:
  3 screens x 3,000 pairs x 2 orders = 18,000 calls per model, 36,000 in all. Image layout as in E7:
  [P0 with the language][Code A image:][A][Code B image:][B]. The calls hold no rating, label or gold column.
- Deviation from the spec (24,000 calls): the original screen is run again in this run, so that all three screens
  of a model come from one runner, environment and device. The E7 baseline runs of the same models are used only as a
  replication check of the original screen.
- Pilot: first 60 calls per model (`calls/pilot.jsonl`: 10 pairs, java 4 / python 3 / cuda 3, both orders, three
  screens). Its gate (`code/pilot_check.py`) checks only that every pilot call has one record; parse rates and time
  are written to `pilot/pilot_summary.txt` and never change the protocol. Pilot calls are not analysed.
- Device: two 24 GB GPU slices (GPU slice size is not a factor). `code/launch_slice.sh` starts `code/worker24.sh` on a slice once the Qwen3-VL grid worker
  there has ended and the slice is free; each unit (model x screen, 6,000 calls) runs whole on one slice; the device
  name and slice are recorded in every manifest. Queue: two pilots, then qwen/gemma4 original, mask, shuffle.

## Outcomes and analysis (`code/e10_analyze.py`, fixed now; tested on synthetic data only)
Gold: `human_preference` of the pair file. Per model x parser x screen x language, and the equal-weight mean of the
three languages:
- S = share of pairs not accepted (accepted = both orders parsed and the same snippet chosen; parse failure = not
  accepted); cond_acc = correct / accepted; E = correct / all pairs; D = share of pairs whose margin direction
  c = (m_AB - m_BA)/2 (effective margins) agrees with gold, ties 0.5; AA / BB counts; first-position rate.
- Contrasts for S, E, D: mask - original, shuffle - original, mask - shuffle. Holm within model x parser x
  language-or-mean x metric (3 tests).
- Against chance (0.5): D and cond_acc of each screen. Holm within model x parser x language-or-mean (6 tests).
- Flips between screens (original-mask, original-shuffle, mask-shuffle): fixed-order flip rate (same order, both
  parsed, different snippet), share of pairs accepted in both screens with a different snippet, share accepted under exactly one screen.
- Intervals: snippet-cluster bootstrap (`E2_E6/common/stats.py`, B 10,000, seed 20261216; one weight matrix per
  language from the pair end points, shared by screens and metrics); equal-weight means average the language
  replicates; two-sided bootstrap p.
- Parsers: strict (exact single line `FINAL_VERDICT: A|B`) primary for S, cond_acc, E; lenient (archive parser)
  alongside. Flips: lenient primary (as in E7), strict alongside. D does not depend on the parser.
- Replication: the original screen against the E7 baseline condition of the same model (Qwen2.5: E7
  `20261217_other_models`, 2g.48gb; Gemma4: E7 `20261217_main`, 1g.24gb, and `20261217_other_models`, 2g.48gb):
  identical raw outputs and same chosen snippet per presentation.
- Independent recomputation: `code/e10_independent_check.py` (no shared code); analysis job `code/analyze_job.sh`
  prints E10_ANALYZE_JOB_OK only if both pass.

## Reading the results (fixed now)
- mask keeps layout and colour, removes every character: a D or cond_acc above 0.5 there means layout and colour
  alone carry a signal that agrees with the human labels.
- shuffle also keeps the characters of each line (density, punctuation, letter shapes) but destroys words and
  identifiers: mask - shuffle isolates character texture; shuffle - original isolates readable words.
- A screen the model has never seen may itself change behaviour (refusal-like parse failures, position preference),
  apart from what it shows. Parse failures, AA/BB and the first-position rate are therefore reported for every
  screen, and S is not read as "less information" on its own.
- All results are reported whatever their direction or significance; there is no directional hypothesis.

## Not done here
Other models, other renderings (only the RQ2 baseline rendering is transformed), human ratings of the transformed
screens, and any change of prompt.
