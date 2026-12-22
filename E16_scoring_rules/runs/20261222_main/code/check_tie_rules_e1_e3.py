#!/usr/bin/env python3
"""Check of analysis/e1_e3_scoring_sensitivity.csv. Point values for E3 are recounted from the raw judge calls with separate code; E1 and
the stored E3 values are compared with E14 A13 and the E3 summary files. No code shared with tie_rules_e1_e3.py."""
import csv, json, math
from collections import defaultdict
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]; PK = RUN.parents[2]; E3 = PK / "E2_E6/E3/runs"; bad = []; n = 0
R = {(r["model"], r["quantity"], r["rule"]): r for r in csv.DictReader(open(RUN / "analysis/e1_e3_scoring_sensitivity.csv"))}


def cmp(key, field, v, tol=2e-4):
    global n; n += 1
    if abs(float(R[key][field]) - float(v)) > tol: bad.append((key, field, R[key][field], v))


gold = {r["protocol_pair_id"]: r for r in csv.DictReader(open(RUN.parents[2] / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv"))}
for run, name in (("20261216_main", "Qwen2.5-VL-7B"), ("20261219_gemma4", "Gemma4-12B"), ("20261220_qwen3", "Qwen3-VL-8B")):
    acc = defaultdict(lambda: defaultdict(list))
    for f in ("raw/pair_calls.jsonl", "raw/self_strip_calls.jsonl", "raw_tess/pair_calls.jsonl"):
        for line in open(E3 / run / f):
            r = json.loads(line); g = gold.get(r["pair"])
            if g is None or g["human_preference"] not in (r["X"], r["Y"]): continue
            if f.startswith("raw_tess") and r["route"] != "tess": continue   # the source route was judged again in the Tesseract run; the analysis uses the main run
            ab, ba = r.get("AB") or {}, r.get("BA") or {}; a, b = ab.get("effective_margin"), ba.get("effective_margin"); s = 1 if g["human_preference"] == r["X"] else -1
            st = "m" if a is None or b is None or not r["judgeable"] else "t" if a == b else "y" if (a - b) * s > 0 else "n"; acc[r["route"]][r["pair"], g["language"]].append(st)
    val = {}
    for rt, P in acc.items():
        assert len(P) == 883, (run, rt, len(P))
        for ru, w in {"A": dict(y=1, t=.5, m=.5, n=0), "B": dict(y=1, t=0, m=0, n=0), "C": dict(y=1, t=.5, m=0, n=0), "D": dict(y=1, n=0)}.items():
            L = []
            for l in ("java", "python", "cuda"):
                z = [(sum(w[x] for x in v if x in w), sum(x in w for x in v)) for (p, q), v in P.items() if q == l]; L.append(sum(a for a, _ in z) / sum(b for _, b in z))
            val[rt, ru] = 100 * sum(L) / 3
    for (rt, ru), v in val.items():
        cmp((name, f"score-averaged accuracy (%), {rt}", ru), "value", v)
        if rt != "image": cmp((name, f"score averaging, {rt} minus image (pp)", ru), "value", v - val["image", ru])
    print(name, "routes", sorted(acc), "repeats", {rt: sorted({len(v) for v in P.values()}) for rt, P in acc.items()})
    for r in csv.DictReader(open(E3 / run / "analysis_plus_dornfix/summary.csv")):
        if r["language"] in ("mean", "equal_weight_mean", "all", "average"): cmp((name, f"score-averaged accuracy (%), {r['route']}", "B"), "value", r["logit_accuracy"])
arm = dict(archive="image_archive", image="image_rerun", text="text"); gap = 0
for r in csv.DictReader(open(PK / "E14_cpu_reanalyses/runs/20261220_main/analysis/A13/gain_tie_rules.csv")):
    if r["section"] == "E1" and r["scope"] == "full" and r["language"] == "equal_weight_mean":
        for ru, s in (("A", "half"), ("B", "err")):
            cmp((r["model"], f"score-averaged accuracy (%), {arm[r['arm']]}", ru), "value", r[f"avg_{s}"])
            if r["arm"] == "archive":
                k = (r["model"], "averaging minus guessing on deferred pairs, archived images (pp)", ru); cmp(k, "value", r[f"gain_{s}"]); gap = max(gap, *(abs(float(R[k][c]) - float(r[f"gain_{s}_{e}"])) for c, e in (("ci_low", "lo"), ("ci_high", "hi"))))
print(f"{n} point values compared, {len(bad)} differ; largest interval gap to A13 {gap:.2f} pp"); print(*bad[:10], sep="\n"); print("E16_E1_E3_CHECK_OK" if not bad else "E16_E1_E3_CHECK_DIFF")
