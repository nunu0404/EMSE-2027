#!/usr/bin/env python3
"""Independent recomputation of the E5 category counts from the raw JSONL (no shared code with e5_analyze.py)."""
import json, re, csv, collections, sys
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
# default: primary pair; "ext" = Addendum A extension (24 GB slice)
EXT = len(sys.argv) > 1 and sys.argv[1] == "ext"
EXT48 = len(sys.argv) > 1 and sys.argv[1] == "ext48"
MODELS, RAW, ANA, LOG = ((("qwen3", "internvl3_5"), "raw_ext24gb", "analysis_ext24gb", "independent_check_ext24gb.log")
                          if EXT else (("qwen3", "gemma", "internvl3_5"), "raw_ext48gb", "analysis_ext48gb", "independent_check_ext48gb.log")
                          if EXT48 else (("qwen", "gemma4"), "raw", "analysis", "independent_check.log"))
V = re.compile(r"FINAL_VERDICT: ([AB])")
calls = {}
for l in open(RUN / "calls/e5_calls.jsonl"):
    c = json.loads(l); calls[c["call_id"]] = c["meta"]
jobs = {(r["source_id"], r["factor"], r["order"]): r for r in csv.DictReader(open(RUN.parents[1] / "jobs.csv"))}
out, worst = [], 0
for m in MODELS:
    d = collections.defaultdict(dict)
    for l in open(RUN / RAW / f"{m}__e5_calls.jsonl"):
        r = json.loads(l); sid, fac, order = r["call_id"].split("|")
        mm = V.fullmatch(r["raw_output"].strip())
        d[(sid, fac)][order] = mm.group(1) if mm else None
    cnt = collections.defaultdict(collections.Counter)
    for (sid, fac), v in d.items():
        assert set(v) == {"AB", "BA"}
        same = jobs[(sid, fac, "AB")]["same_file_hash"].strip().lower() in ("1", "true", "yes")
        a, b = v["AB"], v["BA"]            # AB: A = baseline; BA: A = changed
        if a is None or b is None: cat = "parse_failure"
        elif a == "A" and b == "B": cat = "baseline_consistent"
        elif a == "B" and b == "A": cat = "changed_consistent"
        else: cat = "order_discordant"
        cnt[(fac, "identical" if same else "changed")][cat] += 1
    ref = {(r["factor"], r["subset"]): r for r in csv.DictReader(open(RUN / ANA / "summary.csv"))
           if r["model"] == m and r["language"] == "all"} if (RUN / ANA / "summary.csv").exists() else {}
    for k in sorted(cnt):
        c = cnt[k]; n = sum(c.values())
        line = f"{m:7s} {k[0]:17s} {k[1]:9s} n={n:3d} base={c['baseline_consistent']:3d} chg={c['changed_consistent']:3d} disc={c['order_discordant']:3d} fail={c['parse_failure']:3d} net={100*(c['baseline_consistent']-c['changed_consistent'])/n:+.2f}"
        r = ref.get(k)
        if r:
            dev = max(abs(float(r["baseline_consistent"]) - c["baseline_consistent"]), abs(float(r["changed_consistent"]) - c["changed_consistent"]),
                      abs(float(r["order_discordant"]) - c["order_discordant"]), abs(float(r["parse_failure"]) - c["parse_failure"]))
            worst = max(worst, dev); line += f" | dev {dev:g}"
        else: line += " | no reference row"
        out.append(line)
out.append(f"max count deviation from {ANA}/summary.csv: {worst:g}")
print("\n".join(out)); (RUN / "report" / LOG).write_text("\n".join(out) + "\n")
