"""E20 independent recount: own reader, verdicts re-parsed from raw output, plain counting. Compares every count."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, json, statistics
from collections import Counter
from pathlib import Path
EXP = Path(_REPRO_ROOT); G = EXP / "E7_rq2_fullgrid_gemma4/runs"; R = EXP / "E20_row_gain_controls/runs/20261222_main"
RAW = {"Qwen2.5-VL-7B": ("qwen", G / "20261217_other_models/raw_qwen"), "Gemma4-12B": ("gemma4", G / "20261217_other_models/raw_gemma4"),
       "Gemma-3-12B": ("gemma", G / "20261217_other_models/raw_gemma"), "Qwen3-VL-8B": ("qwen3", G / "20261219_qwen3_24gb/raw"),
       "InternVL3.5-8B": ("internvl3_5", G / "20261217_other_models/raw_internvl3_5")}
C = {"base": "c07__monokai_dark__fs20__wrap80__lnon", "width": "c08__monokai_dark__fs20__wrap60__lnon", "theme_friendly": "c10__friendly_light__fs20__wrap80__lnon", "theme_mono_light": "c11__mono_light__fs20__wrap80__lnon"}
cont = {(r["rq0_id"], r["condition"]): int(r["continuation_rows"]) for r in csv.DictReader(open(EXP / "original_archive/data/render_metadata/grid_render_metadata.csv"))}
B80, B60 = C["base"][5:], C["width"][5:]
labels = {r["protocol_pair_id"] for r in csv.DictReader(open(EXP / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv"))}
main = {}
for r in csv.DictReader(open(R / "analysis/e20_rates.csv")):
    if r["parser"] == "strict" and r["outcome"] == "reversal" and r["change"] != "theme_mean" and r["stratum"] in ("all", "t1", "t2", "t3", "all4"):
        main[(r["model"], r["stratum"], r["gain_bin"], r["change"])] = (int(float(r["accepted_80"])), int(float(r["accepted_both"])), int(float(r["reversed"])))
bad = n = 0
for name, (key, d) in RAW.items():
    pick, marg = {}, {}
    for c, f in C.items():
        for line in open(d / f"{key}__{f}.jsonl"):
            r = json.loads(line); p = r["pair_id"]
            if p not in labels: continue
            t = r["raw_output"].strip(); a, b = r["snippet_first"], r["snippet_second"]
            pick[c, p, r["order"]] = a if t == "FINAL_VERDICT: A" else b if t == "FINAL_VERDICT: B" else None
            if c == "base": marg[p, r["order"]] = (r["effective_margin"], a, b)
    win = lambda c, p: pick[c, p, "AB"] if pick[c, p, "AB"] is not None and pick[c, p, "AB"] == pick[c, p, "BA"] else None  # noqa: E731
    base = {p: win("base", p) for p in labels}; base = {p: w for p, w in base.items() if w}
    conf = {p: 0.0 if marg[p, "AB"][0] is None or marg[p, "BA"][0] is None else abs(marg[p, "AB"][0] - marg[p, "BA"][0]) / 2 for p in base}
    q1, q2 = statistics.quantiles(conf.values(), n=3, method="inclusive")
    cnt = Counter()
    for p, w in base.items():
        _, a, b = marg[p, "AB"]; o = b if w == a else a
        g = (cont[w, B60] - cont[w, B80]) - (cont[o, B60] - cont[o, B80])
        bins = ["all"] + (["negative"] if g < 0 else ["0"] if g == 0 else ["1-2", "1+"] if g <= 2 else ["3+", "1+"]) + (["not 3+"] if g < 3 else []) + (["-3 or less"] if g <= -3 else [])
        now = {k: win(k, p) for k in ("width", "theme_friendly", "theme_mono_light")}
        sts = ["all", "t1" if conf[p] <= q1 else "t2" if conf[p] <= q2 else "t3"] + (["all4"] if all(now.values()) else [])
        for s in sts:
            for bb in bins:
                for k, v in now.items():
                    cnt[s, bb, k, 0] += 1
                    if v: cnt[s, bb, k, 1] += 1; cnt[s, bb, k, 2] += v != w
    for (mn, s, bb, k), v in main.items():
        if mn == name:
            n += 1; mine = tuple(cnt[s, bb, k, h] for h in range(3))
            if mine != v: bad += 1; print("DIFF", name, s, bb, k, mine, v)
print("cells compared", n, "different", bad); print("E20_RECOUNT_OK" if n == 5 * 5 * 8 * 3 and not bad else "E20_RECOUNT_FAIL")
