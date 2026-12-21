# E3 protocol — run `20261220_qwen3`: the E3 experiment with Qwen3-VL-8B as the judge

Frozen 2026-12-20 (UTC) before any call of this run. Requested by the authors on 2026-12-20 so that RQ3 has a
third judge, next to Qwen2.5-VL-7B (run `20261216_main`) and Gemma4-12B (run `20261219_gemma4`). This run repeats run
`20261216_main` with the judge model as the **only** change to what is computed. Everything not named below is exactly
as in `../20261216_main/protocol.md`, including its amendments 1, 2 and 4 and addendum 5, and as in
`../20261219_gemma4/protocol.md` sections 1, 4, 5 and 6; those files are not edited.

## 1. What is identical
- Inputs (`../../jobs.csv`, `../../images.csv`, verified against `../../inputs.sha256`), routes (`image`, `source`,
  `rapid`, `easy`, `easy_pre`, `self`; post hoc `tess` with the repeated `source` route into `raw_tess/`; the
  `self_strip` pass over the `self` transcripts), OCR engines, versions, weights and thread settings (8), prompts (P0,
  the frozen E1 text template, the transcription prompt), decoding (BF16, greedy, batch 1, seed 42, judge
  `max_new_tokens=24`), timing design (30 discarded warm-up judge calls per route and process, 3 repeats, route order
  per repeat `random.Random(20261216 + repeat)`, transcript cache only inside one (repeat, route)), pilot `pilots/p1`
  (first 40 pairs, 1 repeat, six routes) and its technical gate, checks and analysis plan (section 6 of the Gemma4
  protocol, with Qwen3 in place of Gemma4; the comparison with the other two judges is descriptive).
- Code: copies of `../20261219_gemma4/code/` (`e3_run.py`, `e3_run_split.py`, `e3_run_tess.py`, `e3_self_strip.py`,
  `e3_merge_reps.py`, `pilot_gate.py`); every changed line is listed in `code/diff_vs_20261216_main.txt` and
  `code/diff_vs_20261219_gemma4.txt` (the model key, docstrings, merge marker names). Shared code (`E2_E6/common/core.py`,
  the hash-pinned E1 runner and the original RQ1 adapters it imports) is unchanged.
- Split execution as in amendment G1 of the Gemma4 run: each repeat runs whole in one process
  (`e3_run_split.py --only-repeat N` into `raw_repN/`); `e3_merge_reps.py` then writes `raw/` as one job would have.

## 2. What changes
- Judge (and, in the `self` route, transcriber): `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`,
  the revision pinned in the E1 runner and used for this model in E1, E7 and E12, loaded through the E1 code path with
  the default library set (no overlay).
- The `self` transcription limit `max_new_tokens = ceil(1.25 x max source length in tokens / 64) x 64` is computed by
  the unchanged code with the Qwen3 tokenizer; the value is stored in the manifest and reported. The token error rate
  keeps the Qwen2.5 tokenizer as the fixed yardstick.

## 3. Execution and devices
- Workers run `code/split_worker.sh`: pilot + gate -> units `rep1`, `rep2`, `rep3`, `tess` (claim = mkdir; each unit
  whole in one process on one slice) -> merge + `self_strip` (once). Success markers: `E3Q_MAIN_OK`, `E3Q_TESS_OK`.
- Devices (to save time, every free GPU slice is used in parallel): two workers on the two 24 GB MIG slices of
  the shared container GPU (RTX PRO 6000 Blackwell), each bound to 8 CPU cores with `taskset`; a third worker as a
  Slurm job on a 48 GB MIG slice of the same GPU model with 8 cores, which starts when the authors' second Slurm slot
  is free. Slice size is not treated as a factor (decided 2026-12-19). Model weights fit a 24 GB slice
  (E7 ran Qwen3-VL-8B on one); EasyOCR runs on the CPU (`gpu=False`, unchanged).
- What this means: verdicts and transcripts do not depend on the device (greedy decoding, same inputs and code path).
  Timing: every route-level wall time comes from one process on one slice; the slice, CPU set and session of every
  unit are in the manifests and `claims/<unit>.claim/device`, and are reported. Timing is compared between routes
  within a repeat; any comparison across repeats or with the other judges' runs (48 GB slices, Slurm) names the
  devices. The container is shared with other users, so its CPU timing can include contention; this is reported, not
  corrected.
- Resume: the same command again (unchanged rule; a resumed route is flagged `resumed_route`).
- Expected time (estimate; the pilot re-estimates it): Gemma4 needed about 6 h per repeat on a 48 GB slice; Qwen3 is
  expected at a similar or shorter time. With three workers: about 6–8 h for the main run, 1.5 h for `tess`.
