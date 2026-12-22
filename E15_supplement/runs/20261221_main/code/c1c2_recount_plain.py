#!/usr/bin/env python3
"""Independent recount of the main C1 and C2 point values with the standard library only (no numpy, no code shared with
c1_recount.py, c2_bias.py or the reference check.py). Reads the E1 paired.csv and the fold file written by c2_bias.py;
writes logs/C1C2_recount_log.txt and exits non-zero on any mismatch."""
import csv
import math
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
LANGS = ("java", "python", "cuda")
log, bad = [], 0


def close(x, y, tol=5e-4):
    return abs(float(x) - float(y)) <= tol


def note(ok, text):
    global bad
    bad += not ok
    log.append(("OK   " if ok else "DIFF ") + text)


P = [r for r in csv.DictReader(open(RUN.parents[2] / "E1_text_vs_image/results_dornfix/paired.csv")) if r["scope"] == "full"]
judges = sorted({r["model_key"] for r in P})

# ---------------------------------------------------------------- C1: 2x2 counts and kappa (pooled, per language), accuracy at 100%
agr = {(r["judge"], r["scope"]): r for r in csv.DictReader(open(RUN / "analysis/C1_agreement_coverage/agreement_recount.csv"))}
cov = {(r["judge"], r["run"], r["coverage_pct"]): r for r in csv.DictReader(open(RUN / "analysis/C1_agreement_coverage/coverage_recount.csv"))}
for j in judges:
    for scope in LANGS + ("pooled",):
        t = [[0, 0], [0, 0]]
        for r in P:
            if r["model_key"] == j and scope in ("pooled", r["language"]):
                t[r["text_accepted"] != "True"][r["image_rerun_accepted"] != "True"] += 1
        n = sum(map(sum, t))
        p_text, p_img = (t[0][0] + t[0][1]) / n, (t[0][0] + t[1][0]) / n
        expected = n * (p_text * (1 - p_img) + (1 - p_text) * p_img)
        kappa = 1 - (t[0][1] + t[1][0]) / expected
        a = agr[(j, scope)]
        ok = ([t[0][0], t[0][1], t[1][0], t[1][1]] == [int(a[c]) for c in ("both_accept", "text_only_accept", "image_only_accept", "both_defer")]
              and close(kappa, a["kappa"], 1e-9) and close(expected, a["expected_discordance"], 1e-6))
        note(ok, f"C1 agreement {j} {scope}: n={n} both={t[0][0]} text-only={t[0][1]} image-only={t[1][0]} neither={t[1][1]} "
                 f"expected discordance={expected:.2f} kappa={kappa:.4f}")
    for run in ("text", "image_rerun"):
        per = []
        for l in LANGS:
            v = [r[f"{run}_avg_correct"] == "True" for r in P if r["model_key"] == j and r["language"] == l]
            per.append(100 * sum(v) / len(v))
        m = sum(per) / 3
        note(close(m, cov[(j, run, "100")]["accuracy_macro_pct"], 1e-4), f"C1 score-average accuracy at 100% {j} {run}: {m:.4f}%")

# ---------------------------------------------------------------- C2: b-hat and the four rules (point values)
fold = {(r["language"], r["cluster"]): int(r["fold"]) for r in csv.DictReader(open(RUN / "analysis/C2_mean_bias/folds.csv"))}
rules = {(r["judge"], r["arm"], r["scope"], r["rule"]): r for r in csv.DictReader(open(RUN / "analysis/C2_mean_bias/rules.csv"))}


def num(x):
    try:
        v = float(x)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


for j in judges:
    for arm in ("text", "image_rerun", "image_archive"):
        mean_of = {r_: {"cov": [], "cond": [], "E": []} for r_ in "abcd"}
        for l in LANGS:
            S = [r for r in P if r["model_key"] == j and r["language"] == l]
            F = [(fold[(l, r["cluster_i"])], fold[(l, r["cluster_j"])]) for r in S]
            M = [(num(r[f"{arm}_margin_AB"]), num(r[f"{arm}_margin_BA"])) for r in S]
            cache = {}
            tally = {r_: [0, 0] for r_ in "abcd"}  # accepted, correct
            for r, (fa, fb), (m1, m2) in zip(S, F, M):
                key = frozenset((fa, fb))
                if key not in cache:
                    tr = [(x + y) / 2 for (ga, gb), (x, y) in zip(F, M)
                          if ga not in key and gb not in key and x is not None and y is not None]
                    cache[key] = sum(tr) / len(tr)
                human_i = r["human_preference"] == r["snippet_i"]
                # a: stored verdicts
                if r[f"{arm}_accepted"] == "True":
                    tally["a"][0] += 1
                    tally["a"][1] += (r[f"{arm}_strict_choice"] == r["human_preference"])
                if m1 is None or m2 is None:
                    continue
                for r_, shift in (("b", 0.0), ("c", cache[key])):
                    x, y = m1 - shift, m2 - shift
                    pick = "i" if (x > 0 and y < 0) else "j" if (x < 0 and y > 0) else None
                    if pick:
                        tally[r_][0] += 1
                        tally[r_][1] += (pick == "i") == human_i
                if m1 != m2:
                    tally["d"][0] += 1
                    tally["d"][1] += (m1 > m2) == human_i
            for r_ in "abcd":
                acc, cor = tally[r_]
                mean_of[r_]["cov"].append(100 * acc / len(S))
                mean_of[r_]["cond"].append(100 * cor / acc)
                mean_of[r_]["E"].append(100 * cor / len(S))
                t = rules[(j, arm, l, r_)]
                note(acc == int(t["accepted"]) and cor == int(t["correct"]), f"C2 {j} {arm} {l} rule {r_}: accepted {acc}, correct {cor} of {len(S)}")
        for r_ in "abcd":
            t = rules[(j, arm, "language_mean", r_)]
            v = {k: sum(x) / 3 for k, x in mean_of[r_].items()}
            ok = (close(v["cov"], t["coverage_pct"]) and close(v["cond"], t["conditional_accuracy_pct"]) and close(v["E"], t["overall_correct_pct"]))
            note(ok, f"C2 {j} {arm} language mean rule {r_}: coverage {v['cov']:.2f}%, conditional accuracy {v['cond']:.2f}%, "
                     f"overall correct {v['E']:.2f}%")

log.append(f"lines checked: {len(log)}; mismatches: {bad}")
(RUN / "logs/C1C2_recount_log.txt").write_text("\n".join(log) + "\n")
print(log[-1])
print("C1C2_RECOUNT_OK" if bad == 0 else "C1C2_RECOUNT_MISMATCH")
sys.exit(1 if bad else 0)
