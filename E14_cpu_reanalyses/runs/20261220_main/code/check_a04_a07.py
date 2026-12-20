#!/usr/bin/env python3
"""Independent recomputation of the A04 / A07 headline point estimates (does not import the analysis code).

Recomputes from the source files with a separate implementation (csv module + numpy; sklearn for the logistic fit):
  A04  cue features and full-coverage accuracy of the five rules; mean-line rule at 25/50/75% coverage; layout-forest
       accuracy from its stored pair scores; matched-coverage b - c for the mean-line rule and the forest; shorter-line
       pick rates; accepted choices following the cue under conflict; D split by cue; logistic coefficients.
  A07  E2 averaged accuracy and image - text differences; share |b| > |c|; image advantage split by cue.
Prints E14_CHECK_A04_A07_OK when every comparison is within tolerance.
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
csv.field_size_limit(10 ** 9)
ROOT = Path(_REPRO_ROOT + "")
RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
import os  # noqa: E402
_AN = Path(os.environ.get("E14_CHECK_ANALYSIS", RUN / "analysis"))   # override only for development smoke tests
A4, A7 = _AN / "A04", _AN / "A07"
LAB = ROOT / "labels_dorn_corrected"
LANGS = ("java", "python", "cuda")
JUD = {"gemma4": "Gemma4-12B", "qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
TOK = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||[-+*/%=&|!<>^~?:;.,()[\]{}]')
fails, checks = [], [0]


def rd(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def close(name, a, b, tol=1e-6):
    checks[0] += 1
    a, b = float(a), float(b)
    ok = (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol
    if not ok:
        fails.append(f"{name}: recomputed {a!r} vs output {b!r}")


def mean(x):
    return sum(x) / len(x)


# ------------------------------------------------------------------ cues (independent implementation)
snip = {}
for r in rd(LAB / "snippets_552_with_human_ratings.csv"):
    code = r["raw_code"].replace("\r\n", "\n").replace("\r", "\n")
    disp = code.replace("\t", "    ")
    while disp.endswith("\n"):
        disp = disp[:-1]
    ls = disp.split("\n")
    ne = [len(l) for l in ls if l.strip() != ""]
    snip[r["rq0_id"]] = {"mean_nonempty_line_length": sum(ne) / len(ne), "max_line_length": max(len(l) for l in ls),
                         "characters": len(disp), "line_count": len(ls), "tokens": len(TOK.findall(r["raw_code"]))}
out_cues = {r["rq0_id"]: r for r in rd(A4 / "snippet_cues.csv")}
for sid, v in snip.items():
    for k, x in v.items():
        close(f"cue {sid} {k}", x, out_cues[sid][k], 1e-9)

pairs = rd(LAB / "rq1_pairs_9000_seed42.csv")
assert len(pairs) == 8809
full = {(r["reference"], r["language"]): r for r in rd(A4 / "cue_full_coverage.csv")}
for cue in ("mean_nonempty_line_length", "max_line_length", "characters", "line_count", "tokens"):
    per = {}
    for L in LANGS:
        cor = []
        for p in pairs:
            if p["language"] != L:
                continue
            a, b = snip[p["snippet_i"]][cue], snip[p["snippet_j"]][cue]
            pick = p["snippet_i"] if a < b else (p["snippet_j"] if b < a else None)
            cor.append(1.0 if pick == p["human_preference"] else 0.0)
        per[L] = 100 * mean(cor)
        close(f"full {cue} {L}", per[L], full[(cue, L)]["accuracy_pct"])
    close(f"full {cue} eqw", mean(list(per.values())), full[(cue, "equal_weight_mean")]["accuracy_pct"])


def top_share_accuracy(conf, cor, q):
    """accuracy of the q-share most confident items; items tied at the cut contribute fractionally."""
    n = len(conf); k = q * n
    if k >= n:
        return mean(cor)
    order = sorted(range(n), key=lambda i: -conf[i])
    thr = conf[order[math.ceil(k) - 1]]
    above = [i for i in range(n) if conf[i] > thr]
    tied = [i for i in range(n) if conf[i] == thr]
    frac = (k - len(above)) / len(tied)
    return (sum(cor[i] for i in above) + frac * sum(cor[i] for i in tied)) / k


curves = {(r["system"], r["confidence"], r["language"], r["coverage"]): float(r["accuracy_pct"]) for r in rd(A4 / "cue_accuracy_coverage_curves.csv")}
for q in (0.25, 0.5, 0.75):
    vals = []
    for L in LANGS:
        conf, cor = [], []
        for p in pairs:
            if p["language"] != L:
                continue
            a, b = snip[p["snippet_i"]]["mean_nonempty_line_length"], snip[p["snippet_j"]]["mean_nonempty_line_length"]
            conf.append(abs(math.log(a / b)))
            pick = p["snippet_i"] if a < b else (p["snippet_j"] if b < a else None)
            cor.append(1.0 if pick == p["human_preference"] else 0.0)
        vals.append(100 * top_share_accuracy(conf, cor, q))
    close(f"curve mean-line {q}", mean(vals), curves[("mean_nonempty_line_length", "abs_log_ratio", "equal_weight_mean", str(q))])

# ------------------------------------------------------------------ layout forest accuracy from stored scores
fs = {r["protocol_pair_id"]: r for r in rd(A4 / "layout_forest_pair_scores.csv")}
assert len(fs) == 8809
per = {}
for L in LANGS:
    cor = []
    for p in pairs:
        if p["language"] != L:
            continue
        r = fs[p["protocol_pair_id"]]
        si, sj = float(r["score_i"]), float(r["score_j"])
        pick = p["snippet_i"] if si > sj else (p["snippet_j"] if sj > si else None)
        cor.append(1.0 if pick == p["human_preference"] else 0.0)
        assert r["fold_i"] != "" and r["fold_j"] != ""
        assert str(r["fold_i"]) in r["train_folds_excluded"].split("+") and str(r["fold_j"]) in r["train_folds_excluded"].split("+")
    per[L] = 100 * mean(cor)
    close(f"forest {L}", per[L], full[("layout_forest", L)]["accuracy_pct"])

# ------------------------------------------------------------------ matched coverage b - c (mean-line rule, forest), point estimates
pref = {p["protocol_pair_id"]: p for p in pairs}
pl = defaultdict(dict)
for f in ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv"):
    for r in rd(ROOT / "original_archive/results/rq1_viability/pair_level" / f):
        if r["model_key"] in JUD and r["pair_id"] in pref:
            c = r.get("content_margin") or r.get("content_margin_c") or ""
            pl[r["model_key"]][r["pair_id"]] = (r["valid"], c)
con = {(r["judge"], r["contrast"], r["reference"], r["language"]): float(r["diff_pp"]) for r in rd(A4 / "cue_matched_coverage_contrasts.csv")}
for j, name in JUD.items():
    for L in LANGS:
        ids = [p["protocol_pair_id"] for p in pairs if p["language"] == L]
        V = sum(1 for i in ids if pl[j][i][0] in ("True", "true", "1", "1.0"))
        cj, dj = [], []
        for i in ids:
            p = pref[i]
            c = pl[j][i][1]
            cv = float(c) if c not in ("", "nan") else float("nan")
            cj.append(abs(cv) if not math.isnan(cv) else -1.0)
            pick = p["snippet_i"] if cv > 0 else (p["snippet_j"] if cv < 0 else None)
            dj.append(1.0 if pick == p["human_preference"] else 0.0)
        b_val = top_share_accuracy(cj, dj, V / len(ids))
        for ref in ("mean_nonempty_line_length", "layout_forest"):
            conf, cor = [], []
            for i in ids:
                p = pref[i]
                if ref == "layout_forest":
                    a, b = float(fs[i]["score_i"]), float(fs[i]["score_j"])
                    conf.append(abs(a - b)); pick = p["snippet_i"] if a > b else (p["snippet_j"] if b > a else None)
                else:
                    a, b = snip[p["snippet_i"]][ref], snip[p["snippet_j"]][ref]
                    conf.append(abs(math.log(a / b))); pick = p["snippet_i"] if a < b else (p["snippet_j"] if b < a else None)
                cor.append(1.0 if pick == p["human_preference"] else 0.0)
            c_val = top_share_accuracy(conf, cor, V / len(ids))
            close(f"b-c {name} {L} {ref}", 100 * (b_val - c_val), con[(name, "b_minus_c", ref, L)], 1e-6)

# ------------------------------------------------------------------ E1 judge behaviour vs the mean-line cue
E1 = rd(ROOT / "E1_text_vs_image/results_dornfix/paired.csv")
assert len(E1) == 5 * 8809
pick_out = {(r["judge"], r["input"], r["language"]): float(r["shorter_line_pick_pct"]) for r in rd(A4 / "shorter_line_pick.csv")}
fol_out = {(r["judge"], r["input"], r["condition"], r["language"]): float(r["follow_cue_pct"]) for r in rd(A4 / "accepted_follow_cue.csv")}
spl_out = {(r["judge"], r["input"], r["metric"], r["language"]): r for r in rd(A4 / "judge_accuracy_by_cue.csv")}
adv_out = {(r["judge"], r["source"], r["image_input"], r["language"]): r for r in rd(A7 / "image_advantage_by_cue.csv")}
acc = defaultdict(list)
for r in E1:
    a, b = snip[r["snippet_i"]]["mean_nonempty_line_length"], snip[r["snippet_j"]]["mean_nonempty_line_length"]
    short = r["snippet_i"] if a < b else (r["snippet_j"] if b < a else None)
    if short is None:
        continue
    right = short == r["human_preference"]
    for arm in ("text", "image_rerun", "image_archive"):
        key = (r["model_key"], arm, r["language"])
        acc[key + ("pick",)].append(1.0 if r[f"{arm}_avg_choice"] == short else 0.0)
        avg = 1.0 if r[f"{arm}_avg_correct"] == "True" else 0.0
        acc[key + ("D", right)].append(avg)
        if r[f"{arm}_accepted"] == "True":
            acc[key + ("follow", right)].append(1.0 if r[f"{arm}_strict_choice"] == short else 0.0)
for j, name in JUD.items():
    for arm in ("text", "image_rerun", "image_archive"):
        close(f"pick {name} {arm}", mean([100 * mean(acc[(j, arm, L, "pick")]) for L in LANGS]), pick_out[(name, arm, "equal_weight_mean")])
        close(f"follow-conflict {name} {arm}", mean([100 * mean(acc[(j, arm, L, "follow", False)]) for L in LANGS]),
              fol_out[(name, arm, "cue_conflicts_with_ratings", "equal_weight_mean")])
        dr = mean([100 * mean(acc[(j, arm, L, "D", True)]) for L in LANGS])
        dw = mean([100 * mean(acc[(j, arm, L, "D", False)]) for L in LANGS])
        s = spl_out[(name, arm, "average_accuracy", "equal_weight_mean")]
        close(f"D cue right {name} {arm}", dr, s["cue_right_pct"]); close(f"D cue wrong {name} {arm}", dw, s["cue_wrong_pct"])
    for arm in ("image_rerun", "image_archive"):
        a = adv_out[(name, "E1", arm, "equal_weight_mean")]
        for cond, flag in (("cue_right", True), ("cue_wrong", False)):
            d = mean([100 * (mean(acc[(j, arm, L, "D", flag)]) - mean(acc[(j, "text", L, "D", flag)])) for L in LANGS])
            close(f"E1 advantage {name} {arm} {cond}", d, a[f"image_minus_text_{cond}_pp"])

# logistic coefficients (sklearn, unpenalised) for the equal-weight mean
import warnings  # noqa: E402
warnings.filterwarnings("ignore", category=FutureWarning)
from sklearn.linear_model import LogisticRegression  # noqa: E402
lg = {(r["judge"], r["input"], r["language"]): r for r in rd(A4 / "logistic_choice_on_line_length_and_z.csv")}
zz = {p["protocol_pair_id"]: float(p["human_score_i_z"]) - float(p["human_score_j_z"]) for p in pairs}
for j, name in JUD.items():
    for arm in ("text", "image_rerun"):
        bl, bz = [], []
        for L in LANGS:
            X, y = [], []
            for r in E1:
                if r["model_key"] != j or r["language"] != L:
                    continue
                c = r[f"{arm}_content_margin_c"]
                if c in ("", "nan") or float(c) == 0:
                    continue
                X.append((snip[r["snippet_i"]]["mean_nonempty_line_length"] - snip[r["snippet_j"]]["mean_nonempty_line_length"],
                          zz[r["protocol_pair_id"]]))
                y.append(1 if float(c) > 0 else 0)
            X = np.array(X); X = (X - X.mean(0)) / X.std(0)
            m = LogisticRegression(penalty=None, tol=1e-12, max_iter=10000).fit(X, np.array(y))
            bl.append(m.coef_[0][0]); bz.append(m.coef_[0][1])
        r = lg[(name, arm, "equal_weight_mean")]
        close(f"logit len {name} {arm}", mean(bl), r["beta_line_length_diff_per_sd"], 1e-4)
        close(f"logit z {name} {arm}", mean(bz), r["beta_human_z_diff_per_sd"], 1e-4)

# ------------------------------------------------------------------ A07: E2 averaged accuracy, image - text, |b| > |c|
lv = {(r["judge"], r["text_template"], r["input"], r["language"]): float(r["average_accuracy_pct"]) for r in rd(A7 / "averaged_accuracy_by_format.csv")}
dv = {(r["judge"], r["prompt"], r["comparison"], r["placement"], r["language"]): float(r["image_minus_text_pp"]) for r in rd(A7 / "averaged_accuracy_image_minus_text.csv")}
bc = {(r["judge"], r["source"], r["input"], r["language"]): r for r in rd(A7 / "margin_b_vs_c.csv")}
runs = {"P0+": "20261216_main", "P0": "20261217_p0_unchanged"}
for prompt, run in runs.items():
    rows = rd(ROOT / f"E2_E6/E2/runs/{run}/analysis_dornfix/pair_level.csv")
    for j, name in JUD.items():
        acc = defaultdict(list)
        for r in [x for x in rows if x["model"] == j]:
            hx = r["human_preference"] == r["X"]
            a, b = snip[r["X"]]["mean_nonempty_line_length"], snip[r["Y"]]["mean_nonempty_line_length"]
            short = r["X"] if a < b else (r["Y"] if b < a else None)
            for route, fmt in (("image", "image"), ("source", "text")):
                m1, m2 = r[f"{route}_XY_A_marginX"], r[f"{route}_YX_B_marginX"]
                if m1 in ("", "nan") or m2 in ("", "nan"):
                    acc[(fmt, r["language"])].append(0.0)          # missing margin = error (source rule)
                    if short is not None:
                        acc[(fmt, r["language"], short == r["human_preference"])].append(0.0)
                    continue
                m1, m2 = float(m1), float(m2)
                c, bb = (m1 + m2) / 2, (m1 - m2) / 2
                ok = 1.0 if (c != 0 and (c > 0) == hx) else 0.0
                acc[(fmt, r["language"])].append(ok)
                acc[(fmt, r["language"], "bgt")].append(1.0 if abs(bb) > abs(c) else 0.0)
                if short is not None:
                    acc[(fmt, r["language"], short == r["human_preference"])].append(ok)
        tmpl = f"E2 {prompt} source route (instruction before the code)"
        di = mean([100 * mean(acc[("image", L)]) for L in LANGS]); dt = mean([100 * mean(acc[("text", L)]) for L in LANGS])
        close(f"E2 {prompt} {name} image D", di, lv[(name, tmpl, "image[first=A]", "equal_weight_mean")])
        close(f"E2 {prompt} {name} text D", dt, lv[(name, tmpl, "source_text[first=A]", "equal_weight_mean")])
        close(f"E2 {prompt} {name} image-text", di - dt, dv[(name, prompt, "image - source_text", "first=A", "equal_weight_mean")])
        for fmt in ("image", "text"):
            close(f"E2 {prompt} {name} {fmt} share|b|>|c|", mean([100 * mean(acc[(fmt, L, "bgt")]) for L in LANGS]),
                  float(bc[(name, f"E2_{prompt}", f"{fmt}[first=A]", "equal_weight_mean")]["share_abs_b_gt_abs_c_pct"]))
        a = adv_out[(name, f"E2_{prompt}", "image[first=A]", "equal_weight_mean")]
        for cond, flag in (("cue_right", True), ("cue_wrong", False)):
            d = mean([100 * (mean(acc[("image", L, flag)]) - mean(acc[("text", L, flag)])) for L in LANGS])
            close(f"E2 {prompt} advantage {name} {cond}", d, a[f"image_minus_text_{cond}_pp"])
# E1 share |b| > |c|
cnt = defaultdict(list)
for r in E1:
    for arm in ("text", "image_rerun"):
        b, c = r[f"{arm}_position_margin_b"], r[f"{arm}_content_margin_c"]
        if b in ("", "nan") or c in ("", "nan"):
            continue
        cnt[(r["model_key"], arm, r["language"])].append(1.0 if abs(float(b)) > abs(float(c)) else 0.0)
for j, name in JUD.items():
    for arm in ("text", "image_rerun"):
        close(f"E1 share|b|>|c| {name} {arm}", mean([100 * mean(cnt[(j, arm, L)]) for L in LANGS]),
              float(bc[(name, "E1", arm, "equal_weight_mean")]["share_abs_b_gt_abs_c_pct"]))
# reused E1 primary-arm numbers
prim = {(r["model_key"], r["image_arm"], r["metric"], r["language"]): float(r["image_minus_text_pp"]) for r in rd(A7 / "rq1_image_minus_text_by_arm.csv")}
for k, v in {"qwen": 22.1, "qwen3": 3.0, "gemma": -18.6, "gemma4": -1.6, "internvl3_5": 4.6}.items():
    close(f"same-environment rejection delta {k}", round(prim[(k, "image", "rejection", "equal_weight_mean")], 1), v, 1e-9)

print(f"checks: {checks[0]}, failures: {len(fails)}")
for f in fails[:50]:
    print("FAIL", f)
if not fails:
    print("E14_CHECK_A04_A07_OK")
else:
    sys.exit(1)
