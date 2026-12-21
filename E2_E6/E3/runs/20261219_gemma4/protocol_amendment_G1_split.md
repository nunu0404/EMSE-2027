# E3 Gemma4 run, amendment G1: job 1 split over two GPU jobs by repeat (written 2026-12-20, before any call)

`protocol.md` is unchanged. Written and hashed (`logs/amendment_G1_before_run.sha256`) before job 1 of section 3 had
started: no pilot, raw or claim folder of this run existed.

Reason: time. Job 1 was estimated at 13–17 h on one slice; it is run on two GPU slices instead.

What changes (execution only):
1. Job 1 is replaced by two jobs that run `code/split_worker.sh`, each on a 48 GB MIG slice of an RTX PRO 6000
   Blackwell with 8 CPU cores (the device class of section 3 / amendment 3).
2. Pilot and technical gate are unchanged (`code/e3_run.py`, `code/pilot_gate.py`, `pilots/p1/`); the pilot runs in
   whichever job claims it first, and no repeat starts before the gate has passed.
3. Each of the three repeats runs whole in one process: `code/e3_run_split.py --only-repeat N --out raw_repN/`.
   `e3_run_split.py` is `e3_run.py` with only this option added (`code/diff_split_vs_e3_run.txt`): same routes, same
   route order per repeat (`random.Random(20261216 + N)`), same warm-up (30 discarded judge calls per route at the
   start of every process, as for any resumed session), same timers, decoding and transcript cache rule.
   The jobs take the next unclaimed repeat (claim = mkdir); a repeat whose owning job Slurm reports as ended is taken
   over and resumed with the unchanged resume rule.
4. When all three repeats are done, `code/e3_merge_reps.py` writes `raw/` as the single job would have: the
   per-repeat `pair_calls.jsonl`, `transcripts.jsonl` and `errors.jsonl` concatenated in repeat order (lines
   byte-copied), all sessions in `manifest.json`, checks and hashes in `raw/split_merge.json`. The unchanged
   `self_strip` pass then runs on `raw/`. Success marker: `E3G_MAIN_OK`.
5. Scheduling: the second split job starts after the Tesseract job (job 2).

What this means for the results:
- Verdicts and transcripts do not depend on the split (greedy decoding, same inputs and code path per repeat).
- Timing: each route-level wall time still comes from one process on one slice, as before. Different repeats may
  now come from different (same-class) slices and may run at the same time as each other; the session and device of
  every repeat are in the manifest and are reported. The Qwen2.5 run had all repeats in one job, so any comparison of
  timing between repeats, or a pooled timing over repeats, notes this difference.
