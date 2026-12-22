#!/usr/bin/env python3
"""Position of the output format in the E13 requests, and identity of their source text with the E1 text prompt. Prints E23_LAYOUT_OK."""
import hashlib, json, sys
from pathlib import Path
EXP = Path(__file__).resolve().parents[4]; KEY = "Return exactly one line"; h = {}; n = dict(source=0, base=0); ok = dict(source=0, base=0); same = 0
for o in ("AB", "BA"):
    for l in open(EXP / f"E1_text_vs_image/results/raw/qwen/text_{o}.jsonl"): r = json.loads(l); h[r["snippet_first"], r["snippet_second"]] = r["prompt_sha256"]
for l in open(EXP / "E13_frontier_api/runs/20261219_api3/calls/e13_calls.jsonl"):
    c = json.loads(l); m = c["meta"]; q = c["content"]; k = m["condition"]
    if k == "source":
        t = q[0]["text"]; n[k] += 1; ok[k] += len(q) == 1 and t.count(KEY) == 1 and t.index("Code A:") < t.index("Code B:") < t.index(KEY); same += hashlib.sha256(t.encode()).hexdigest() == h.get((m["first"], m["second"]))
    elif k == "base":
        first = min(i for i, x in enumerate(q) if x["type"] == "image"); n[k] += 1; ok[k] += any(KEY in x.get("text", "") for x in q[:first]) and not any(KEY in x.get("text", "") for x in q[first:])
print(f"source text requests with the code before the output format: {ok['source']} of {n['source']}"); print(f"source text requests equal to the E1 text prompt (SHA-256): {same} of {n['source']}"); print(f"image requests with the output format before the first image: {ok['base']} of {n['base']}")
good = n == ok == dict(source=1766, base=1766) and same == 1766; print("E23_LAYOUT_OK" if good else "E23_LAYOUT_FAIL"); sys.exit(not good)
