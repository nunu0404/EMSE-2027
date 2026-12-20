#!/usr/bin/env python3
"""Freeze the text template, write examples, and select the 30 replay pairs.

Run once before any inference. The replay selection reads the rating-gap
stratum (difficulty) from the scoring key only to balance the audit sample;
nothing from the scoring key reaches a model input.
"""
import csv, hashlib, json, random, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))
import e1_run as R

cfg = R.E1 / "config"
p0 = R.p0_template()
template = R.text_template_string(p0)
(cfg / "text_template.txt").write_text(template, encoding="utf-8")
codes = R.load_codes()
collisions = [k for k, v in codes.items() if R.FENCE in v]
backticks = [k for k, v in codes.items() if "`" in v]
jobs = {o: R.load_jobs(o) for o in ("AB", "BA")}
examples = {}
for lang in ("java", "python", "cuda"):
    job = next(j for j in jobs["AB"] if j["language"] == lang and j["pilot"] == "True")
    prompt = R.build_text_prompt(p0, lang, codes[job["first"]], codes[job["second"]])
    (cfg / f"example_prompt_{lang}_{job['protocol_pair_id']}_AB.txt").write_text(prompt, encoding="utf-8")
    examples[job["protocol_pair_id"]] = hashlib.sha256(prompt.encode()).hexdigest()
# every prompt must contain both codes verbatim and round-trip
n = 0
for order in ("AB", "BA"):
    for job in jobs[order]:
        a, b = codes[job["first"]], codes[job["second"]]
        prompt = R.build_text_prompt(p0, job["language"], a, b)
        head, rest = prompt.split("Code A:\n```\n", 1)
        body_a, rest = rest.split("```\n\nCode B:\n```\n", 1)
        body_b, tail = rest.split("```\n\n" + R.SPLIT_MARK, 1)
        assert body_a == R.code_block_body(a) and body_b == R.code_block_body(b)
        assert head == p0.split(R.SPLIT_MARK)[0].format(language=job["language"])
        assert tail == p0.split(R.SPLIT_MARK)[1]
        n += 1

key = {r["protocol_pair_id"]: r for r in csv.DictReader(open(R.SPEC / "scoring_key.csv", encoding="utf-8-sig"))}
pairs = {r["protocol_pair_id"]: r for r in csv.DictReader(open(R.PKG / "data/pairs/rq1_pairs_9000_seed42.csv", encoding="utf-8-sig"))}
rng = random.Random(20261216)
cells = {}
for job in jobs["AB"]:
    if job["pilot"] == "True":
        cells.setdefault((job["language"], key[job["protocol_pair_id"]]["difficulty"]), []).append(job["protocol_pair_id"])
extra = {("java", "easy"), ("python", "medium"), ("cuda", "hard")}
chosen = []
for cell in sorted(cells):
    chosen += rng.sample(sorted(cells[cell]), 4 if cell in extra else 3)
assert len(chosen) == 30
with open(cfg / "replay_pairs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protocol_pair_id", "language", "difficulty", "snippet_i", "snippet_j"])
    for pid in sorted(chosen):
        w.writerow([pid, pairs[pid]["language"], key[pid]["difficulty"], pairs[pid]["snippet_i"], pairs[pid]["snippet_j"]])
frozen = {
    "p0_sha256": R.P0_SHA,
    "text_template_sha256": R.sha256_text(template),
    "fence": R.FENCE,
    "code_serialisation": "raw_code verbatim (tabs, blank lines, comments kept); one trailing newline added only if absent; no language tag on the fence; no line numbers; no wrapping",
    "snippets_with_fence_collision": collisions,
    "snippets_with_any_backtick": sorted(backticks),
    "prompts_round_trip_checked": n,
    "example_prompt_sha256": examples,
    "replay_selection": "pilot pairs, 3 per language x rating-gap stratum, +1 in java/easy, python/medium, cuda/hard; random.Random(20261216)",
    "replay_pairs_sha256": R.sha256_file(cfg / "replay_pairs.csv"),
}
(cfg / "frozen_template.json").write_text(json.dumps(frozen, indent=2) + "\n")
print(json.dumps(frozen, indent=2))
