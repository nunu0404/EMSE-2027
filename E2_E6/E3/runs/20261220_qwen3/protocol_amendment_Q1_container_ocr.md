# E3 Qwen3 run, amendment Q1: rerun of the OCR routes of repeats 1 and 2 (written 2026-12-21, before any analysis output was read)

`protocol.md` is unchanged. Found by the pre-specified OCR identity check (protocol section 5 of the Gemma4 run) at the
start of the analysis job (00:55 UTC); that job was cancelled at once, before any quality or timing output was written.

What happened: repeats 1 and 2 ran in the container on the two 24 GB slices. The container has no `libGL.so.1`, so
OpenCV could not be imported and every call of the three OCR routes failed: `rapid`, `easy` and `easy_pre` have
`transcript_status = engine_error` (ImportError libGL.so.1) for all 504 images in both repeats, so all their pairs were
unjudgeable. Repeat 3 (Slurm, host) and the Tesseract unit (container; Tesseract does not use OpenCV) match the Qwen2.5
run byte for byte. The routes `image`, `source` and `self` do not use OpenCV and are not affected. The pilot ran in the
container as well; its technical gate checks completeness and infrastructure errors only and did not catch this.

What changes (execution only; no code path, input, prompt or decoding changes):
1. `code/q1_prepare.py` moves `raw_rep1/`, `raw_rep2/` and the merged `raw/` to `*_container_nolibgl/` folders (kept as
   they are) and writes new `raw_rep1/`, `raw_rep2/` with the rows of `image`, `source`, `self` byte-copied; in the
   container session of each manifest the route events of the three failed routes are moved to
   `q1_removed_route_events`.
2. `code/q1_ocr_job.sh <rep>` reruns `rapid`, `easy`, `easy_pre` of that repeat with the unchanged runner
   (`e3_run_split.py --only-repeat <rep> --routes rapid,easy,easy_pre`) on a Slurm 48 GB MIG slice with 8 cores, the
   device of repeat 3; it first checks that the OCR packages import. The two repeats run as two jobs at the same time.
   The new session warms up only these three routes and runs them in the order `random.Random(20261216 + rep)` gives
   for this three-route list; their position in the repeat therefore differs from a six-route session.
3. `code/q1_merge_job.sh` merges with `code/e3_merge_reps_q1.py` (= `e3_merge_reps.py` with the expected row count taken
   from the routes of all sessions of a folder; `code/diff_merge_q1.txt`) and reruns the `self_strip` pass on the new
   `raw/`.
4. The analysis chain (`code/post/`, frozen in `logs/analysis_code_before_results.sha256`) then runs unchanged.

What this means for the results: OCR transcripts and verdicts of the rerun routes are expected to equal repeat 3 and
the Qwen2.5 run (deterministic engines and greedy decoding); the identity check reports this. Timing of the three OCR
routes in repeats 1 and 2 comes from a Slurm session (same device class as repeat 3), while `image`, `source` and `self`
of these repeats were timed in the container on 24 GB slices; both are reported with their device.
