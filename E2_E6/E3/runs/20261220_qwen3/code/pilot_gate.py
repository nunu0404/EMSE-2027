#!/usr/bin/env python3
"""Technical gate after the 40-pair pilot (protocol section 4).  Reads only the pilot's own files; never the scoring
key and never a verdict or an accuracy.  Passes when: the last pilot session is `complete`; 240 pair rows
(40 pairs x 6 routes, 1 repeat) with unique (repeat, route, pair) keys; no infrastructure error was logged; every
judgeable pair has a recorded output for both orders.  Prints the wall time per route for the time estimate.
usage: pilot_gate.py <pilot_dir>"""
import json
import sys
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1])
man = json.loads((d / "manifest.json").read_text())
s = man["sessions"][-1]
rows = [json.loads(x) for x in open(d / "pair_calls.jsonl") if x.strip()]
keys = Counter((r["repeat"], r["route"], r["pair"]) for r in rows)
err = d / "errors.jsonl"
n_err = sum(1 for x in open(err) if x.strip()) if err.exists() else 0
routes = Counter(r["route"] for r in rows)
missing_out = sum(1 for r in rows if r["judgeable"] and not (r.get("AB") and r.get("BA")))
problems = []
if s.get("status") != "complete":
    problems.append(f"session status {s.get('status')}")
if len(rows) != 240 or len(keys) != 240 or max(keys.values()) != 1:
    problems.append(f"rows {len(rows)}, unique keys {len(keys)}")
if sorted(routes) != sorted(["image", "source", "rapid", "easy", "easy_pre", "self"]) or set(routes.values()) != {40}:
    problems.append(f"routes {dict(routes)}")
if n_err:
    problems.append(f"{n_err} logged errors")
if missing_out:
    problems.append(f"{missing_out} judgeable pairs without both outputs")
env = s.get("environment", {})
print("pilot device:", env.get("cuda_device_name"), "self_max_new_tokens:", s.get("self_max_new_tokens"),
      "max_source_tokens:", s.get("max_source_tokens"), "warmup_s:", s.get("warmup_s"))
print("pilot wall s per route:", {e["route"]: e["wall_s"] for e in s["route_events"] if e["event"] == "route"})
if problems:
    print("PILOT_GATE_FAIL " + "; ".join(problems))
    sys.exit(1)
print("PILOT_GATE_OK")
