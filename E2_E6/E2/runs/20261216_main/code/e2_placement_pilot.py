#!/usr/bin/env python3
"""Placement pilot (validity only): where the mandated sentence is inserted into P0.
6 pairs (2 per language, seed 20261216) x 4 cells x {image, source} x 3 placements.
Verdict direction is not inspected; scoring_ONLY.csv is not opened."""
import json, random, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2] / "common"))
import prep_lib as L
ADDED = "Choose the label printed before the preferred snippet. Labels may appear in either order."
p0 = L.p0_template()
first, rest = p0.split("\n\n", 1)


def variant(name, language):
    if name == "after_first_paragraph":
        t = first + "\n\n" + ADDED + "\n\n" + rest
    elif name == "same_paragraph_as_task":
        t = first + " " + ADDED + "\n\n" + rest
    elif name == "end_after_output_example":
        t = p0 + "\n\n" + ADDED
    return t.format(language=language)


calls = [json.loads(l) for l in open(RUN / "pilots/e2_calls_superseded_before_freeze.jsonl")]
codes = L.load_codes()
rng = random.Random(20261216)
pairs = []
for lang in ("java", "python", "cuda"):
    ps = sorted({c["meta"]["pair"] for c in calls if c["meta"]["language"] == lang})
    pairs += rng.sample(ps, 4)[:2]
out = []
for c in calls:
    m = c["meta"]
    if m["pair"] not in pairs:
        continue
    for v in ("after_first_paragraph", "same_paragraph_as_task", "end_after_output_example"):
        p = variant(v, m["language"])
        if m["route"] == "image":
            content = [{"type": "text", "text": p}] + c["content"][1:]
        else:
            content = [{"type": "text", "text": p + "\n\n" + f"Code {m['first_label']}:\n" + L.fenced(codes[m["first"]])
                        + "\n\n" + f"Code {m['second_label']}:\n" + L.fenced(codes[m["second"]])}]
        out.append({"call_id": c["call_id"] + "|" + v, "meta": {**m, "placement": v}, "content": content})
print(len(out), L.write_jsonl(RUN / "pilots/placement_pilot_calls.jsonl", out))
