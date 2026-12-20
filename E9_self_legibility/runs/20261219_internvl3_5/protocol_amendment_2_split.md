# E9X protocol amendment 2 (2026-12-19, about 15:00 UTC, before any pilot or main call) — the run is shared by two GPU jobs

Decided on 2026-12-19 to shorten the run: Slurm job 654 (one GPU, `code/run_job.sh`) was still pending
behind the E7 grid jobs. When this amendment was written, `pilot/raw/` and `raw/` were empty: no E9X call had been made.

**What changes (execution only).**
- The 2,208 main calls are split into 16 consecutive chunk files of 138 calls (`calls/chunks/main_internvl3_5.cNN.jsonl`,
  order in `calls/chunks/queue.txt`, hashes in `calls/chunks/SHA256SUMS`). Concatenated, the chunks are byte-identical
  to the frozen `calls/main_internvl3_5.jsonl` (checked by `code/e9x_split.py`, which also checks the frozen hash).
- Two Slurm GPU jobs with the request of job 654 (one 48 GB slice, 8 CPUs, 60 GB, 2 days) run
  `code/split_job.sh`. The pilot (60 calls) runs first, in whichever job claims it; no main chunk starts before all
  60 pilot calls are written (the pilot gate of item 5 is unchanged). Each job then takes the next unclaimed chunk and
  runs it to the end with the same runner and restart rule as `code/run_job.sh` (`E2_E6/common/run_job.sh`, resumable
  by call id, up to 6 restarts per file). A chunk whose job Slurm reports as ended is taken over by the other job.
- Chunk outputs go to `raw_chunks/`. The job that finishes the last chunk runs `code/e9x_merge.py`, which writes
  `raw/internvl3_5__main_internvl3_5.jsonl` in the order of the frozen calls file, copying every output line
  unchanged, and stops unless every call id of the calls file appears exactly once. It also writes
  `raw/internvl3_5__main_internvl3_5.merge.json` (chunk files, line counts, SHA-256, device of every session).
- Job 654 is cancelled before it started. `code/run_job.sh` stays unchanged (listed in `logs/frozen_before_run.sha256`)
  and is not used.

**What does not change.** Model, revision, processor, prompt, images, calls, max_new_tokens 2,048, greedy decoding,
batch size 1, runner, pilot gate, analysis code and analysis plan (items 1–8). Calls are independent (greedy, batch
size 1), so which job runs a call does not enter the model input. Both jobs request the same GPU size; the device of
every session is recorded in the chunk manifests (GPU slice size is not a factor, item 7).

**Checked before use.** On a copy of this folder with a stand-in runner that writes one line per call (no model):
two concurrent jobs took disjoint chunks (8 each), the merge reproduced the call order of the frozen file with 2,208
lines and no duplicate; a chunk left with a partial output by a job that Slurm reports as COMPLETED was taken over and
completed without duplicates.

Hashes of the new files: `logs/amendment2_before_run.sha256`.
