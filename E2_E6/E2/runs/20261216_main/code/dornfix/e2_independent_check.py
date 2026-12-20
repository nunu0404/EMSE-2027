#!/usr/bin/env python3
"""Independent recomputation of the E2 position and label effects from raw JSONL (no shared code with e2_lib /
e2_analyze): strict parser, complete cases per route, per-language means, equal-weight language mean.
Dorn-Java re-scoring copy: LABEL_DIR=<dir> e2_independent_check.py _dornfix|_dornfix_original; only the pairs in
$LABEL_DIR/E2_scoring_ONLY.csv are used; checks analysis<suffix>/summary.csv, log in analysis<suffix>/."""
import json, re, csv, collections, sys, os
from pathlib import Path
RUN = Path(__file__).resolve().parents[2]
SUFFIX = sys.argv[1]
assert SUFFIX in ("_dornfix", "_dornfix_original")
LABEL_DIR = Path(os.environ["LABEL_DIR"])  # no default: the job sets it
assert (LABEL_DIR.name == "original") == (SUFFIX == "_dornfix_original"), (LABEL_DIR, SUFFIX)
keep = {r["protocol_pair_id"] for r in csv.DictReader(open(LABEL_DIR / "E2_scoring_ONLY.csv"))}
V = re.compile(r"FINAL_VERDICT: ([AB])")
LANGS = ["java", "python", "cuda"]
lang = {}
for l in open(RUN / "calls/e2_calls.jsonl"):
    c = json.loads(l); lang[c["meta"]["pair"]] = c["meta"]["language"]
ref = collections.defaultdict(dict)
for r in csv.DictReader(open(RUN / f"analysis{SUFFIX}/summary.csv")):
    ref[(r["model"], r["route"], r["metric"], r.get("language", "mean"))] = r
out, worst = [], 0.0
models = [m for m in ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"] if (RUN / f"raw/{m}__e2_calls.jsonl").exists()]
for m in models:
    rows = [json.loads(l) for l in open(RUN / f"raw/{m}__e2_calls.jsonl")]
    if len(rows) != 7200:
        out.append(f"{m}: {len(rows)} calls, incomplete - skipped"); continue
    x = collections.defaultdict(dict)       # (route, pair) -> {(x_position, x_label): 1/0/None}
    for r in rows:
        pair, order, labs, route = r["call_id"].split("|")
        if pair not in keep: continue
        mm = V.fullmatch(r["raw_output"].strip())
        xpos = "first" if order == "AB" else "second"
        xlab = labs[0] if order == "AB" else labs[1]
        x[(route, pair)][(xpos, xlab)] = None if not mm else int(mm.group(1) == xlab)
    for route in ("image", "source"):
        pos, lab = collections.defaultdict(list), collections.defaultdict(list)
        for (ro, pair), c in x.items():
            if ro != route or len(c) != 4 or any(v is None for v in c.values()): continue
            pos[lang[pair]].append((c[("first", "A")] + c[("first", "B")] - c[("second", "A")] - c[("second", "B")]) / 2)
            lab[lang[pair]].append((c[("first", "A")] + c[("second", "A")] - c[("first", "B")] - c[("second", "B")]) / 2)
        for name, d in (("position_effect", pos), ("label_effect", lab)):
            est = 100 * sum(sum(d[l]) / len(d[l]) for l in LANGS) / 3
            n = sum(len(d[l]) for l in LANGS)
            cand = [v for k, v in ref.items() if k[:3] == (m, route, name) and k[3] in ("all", "mean", "equal_weight_mean")]
            line = f"{m:12s} {route:6s} {name:15s} n={n} estimate={est:+.4f}"
            if cand:
                dev = abs(float(cand[0]["estimate"]) - est); worst = max(worst, dev); line += f" | dev vs pipeline {dev:.2e}"
            else: line += " | no reference row"
            out.append(line)
out.append(f"max deviation: {worst:.3e}")
print("\n".join(out)); (RUN / f"analysis{SUFFIX}/independent_check.log").write_text("\n".join(out) + "\n")
