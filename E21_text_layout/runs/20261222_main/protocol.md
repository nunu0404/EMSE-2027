# E21 — Text request with the layout of the image request (frozen before any main call)

Question: 40-53% of the pair outcomes differ between the text request and the image request. The two requests also differ in
layout: the image request gives the whole instruction (with the output format) first and the two codes last; the text
request of E1 puts the two codes before the output format. How much of the difference stays when the layout is the same?

## Requests (one user message, parts in this order)
| condition | part 1 | then | last |
|---|---|---|---|
| I  image (stored, E1 same-environment run) | whole P0 | "Code A image:" + image, "Code B image:" + image | - |
| T0 text (stored, E1) | P0 up to the blank line before "Return exactly one line:" | "Code A:" + fenced code, "Code B:" + fenced code | "Return exactly one line: ..." |
| TM text, matched layout (NEW) | whole P0, same string as in I | part 2 "Code A:\n```\n<code>```", part 3 "Code B:\n```\n<code>```" | - |

- Same words as the image request except that " image" is dropped from the two headers, because no image is shown.
- The code blocks are character-identical to T0, so T0 and TM differ only in where the output format stands and how the
  parts are joined (separate message parts, as in I). Raw source text, no line wrapping, no line numbers.

## Sample and runs
- The 883 fixed pairs (`pilot883.csv`: 283 Java, 300 Python, 300 CUDA), both orders, five judges: 8,830 calls.
- Runner: `e1_run.py` imported unchanged (same loading, chat template call, greedy decoding, 24 new tokens, verdict
  logits); only the message content differs. Same pinned model revisions and package versions. One process per judge, calls
  in one random order (seed 20261222), 48 GB slice as in E1; the device is recorded in every manifest.
- Replay check in the same process: 30 of the 883 pairs (first 10 per language in file order), both orders, T0 request;
  input ids and raw output are compared with the stored E1 calls. Reported whatever the result.
- No rating, label or difficulty is read by the runner.

## Analysis (pairs of the 883 set; outcome = snippet i / snippet j / deferred)
- Primary, per judge: share of pairs whose outcome differs between TM and I; beside it T0 vs I on the same pairs and the
  paired difference (TM vs I) - (T0 vs I). Also T0 vs TM: the change caused by the layout alone.
- Secondary: reversals among pairs accepted in both; coverage, conditional accuracy and overall correct of the three
  conditions; parse failures; the same with the lenient parser.
- Parser: strict (exact line) primary, lenient secondary. Pooled over pairs (primary) and mean of the three languages.
- Intervals: 95% percentile, snippet-cluster bootstrap within language, 10,000 draws, seed 20261222. No p values.
- Reading rule, per judge: the wording "outcomes change with the input format" is kept for equal layouts if the lower end of
  the TM vs I interval is above the upper end of the T0 vs TM interval; else the text states both numbers without ranking them.
- Not covered: the medium itself (glyphs, colour, 80-column wrapping, line order in the picture) stays bundled.

## Amendment 1 (written before any main call; only the 12-call smoke tests had been run, their outcomes not tabulated)
- The 48 GB queue has no start time. Qwen2.5, Qwen3, InternVL3.5 and Gemma4 run on the two idle 24 GB slices; Gemma-3 (peak
  24.5 GB) stays on a 48 GB slice through Slurm, as in the first version.
- Because the stored T0 and I calls come from 48 GB slices, the four 24 GB judges also run T0 for all 883 pairs in the same
  process, in one random order with TM (T0 same-device). Layout alone = TM vs T0 same-device. Device check = T0 same-device vs
  stored T0; it is reported beside every contrast that crosses devices (TM vs I). For Gemma-3 the stored T0 is on the same slice size.
- Added contrast for the 24 GB judges: T0 same-device vs I, so that the paired difference (TM vs I) - (T0 vs I) uses two arms
  from one device. The stored T0 vs I is also given. Everything else is unchanged. Calls: 4 x 3,532 + 1,826 = 15,954.

## Amendment 2 (before any outcome was tabulated)
- Gemma4 stopped after 349 of 3,532 calls: the longest prompts (over 2,100 tokens) did not fit on the 24 GB slice. The 349 rows are
  kept. The run resumes with `run_tm_lowmem.py`: modules that a text request never uses stay on the CPU, the allocator cache is
  emptied between calls. 30 calls repeated this way on the same slice gave the same input ids, output and margin as the stored rows.
- Gemma-3 now runs the same way on the same slice, with T0 for all 883 pairs, so all five judges have one design: TM and T0 on
  a 24 GB slice, in one random order; I stored from 48 GB. The Slurm job (1141) is cancelled; it never started.
  Total calls: 5 x 3,532 = 17,660. T0 same-device for Gemma-3 is therefore the new run, not the stored one.
