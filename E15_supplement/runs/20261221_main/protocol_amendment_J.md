# Protocol amendment J (Java selection check) — interpretations fixed before any model call on these pairs

Written 2026-12-21T07:43:09Z, after the data audit and the sample draw, before any judge call of experiment E15_J was started.
protocol.md is unchanged. No model output on these pairs existed or was read when the points below were fixed.

J-1. Duplicate rule. Section 4 says "one kept per duplicate group, existing snippets first". The audit found exactly
one group of identical whitespace-normalised source among the 421 archive Java snippets, and both members are snippets
of the existing 313 (Scalabrino files 1 and 73 = rq0_0189 and rq0_0248). No candidate is a duplicate of anything.
Both existing snippets stay in the pool (the control sample has to be drawn from the 313 as they were used); the pair
made of these two snippets is removed from the candidate pairs by the "identical normalised source" rule.

J-2. Sampling call and "same per-pair random priorities". The original code
(experiments/rq0_viability/scripts/prepare_stage3_full_selected.py, build_full_pair_set; same logic in
original_archive/code/00_data_preparation/build_pair_sets.py) draws rng.sample(level_rows, 1000) per stratum with one
random.Random(42), strata in the order easy (|dz| >= 1), medium (>= 0.5), hard (>= 0.2), candidate pairs enumerated as
itertools.combinations of the sorted snippet ids. That call gives no priority to pairs that are not drawn. Here the
enumeration, strata, seed and stratum order are the same, and the draw per stratum is
perm = rng.sample(level_rows, len(level_rows)), i.e. one uniformly random order of all candidate pairs of the stratum.
The index of a pair in perm is its priority. Full-eligible sample = first 1,000 of perm; control sample = first 1,000
of perm whose two snippets are both among the 313. Each is a simple random sample without replacement of its
population. Check: the literal original call, run on the 313 snippets with the original z, reproduces the archived
3,000 Java pairs exactly (3,000/3,000, code/j_samples.py check 0).

J-3. z and strata of the control sample. z is recomputed within study (population SD, as in the original) over all
eligible snippets of that study (Buse 100, Dorn 121, Scalabrino 200). The control sample uses these same z values and
strata; only its snippet population is restricted to the 313. The strata of the existing 2,809 pairs were defined with
z over the 313, so a pair can sit in a different stratum here.

J-4. Identifiers and order. New snippets are named jnew_<study>_<file number>; in the sorted enumeration they come
before the rq0_* ids. Order AB = the first id of the sorted pair is shown first, as in the original pair file.

J-5. Previously excluded pairs. Pairs among the 191 pairs dropped by the label correction are neither removed nor
added on purpose; they enter only if the draw selects them and their |dz| under the new z is at least 0.2
(2 pairs in the full-eligible sample, 3 in the control sample).

J-6. Where the CPU steps ran. The audit/render script (about 22 s), the sampler and the call builder were run in the
container with <HOME>/miniconda3/bin/python, because the Slurm CPU job submitted for the first of them
(847) stayed pending on priority and was cancelled by its submitter. Rendering is deterministic; all 313 existing Java
PNGs were reproduced byte-identically in the same process before the 108 new images were written.

J-7. Identical requests. meta.request_sha256 (texts and image hashes of the request) identifies identical requests.
Within E15_J every request is unique and is run once; a pair in both samples (1,632 pairs) is scored in both from the
same output. calls/java_shared_requests.csv lists the 30 image and 30 text requests that also exist in earlier call
files (G1 P0 80-column image calls of this run; E2 unmodified-P0 calls). They are kept in the J call files so that
both samples come from one run on one device; the earlier outputs can be compared as a repeat, not substituted.
