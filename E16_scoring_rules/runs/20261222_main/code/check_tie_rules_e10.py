#!/usr/bin/env python3
"""Independent check of analysis/e10_*.csv: own reader (standard library), own tie/missing classes from the raw records, own bootstrap (another seed) and Holm. E16_E10_CHECK_OK."""
import csv, json, math, re
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parents[1]; R = RUN.parents[2]; RAW = R/"E10_glyph_vs_layout/runs/20261219_main/raw"; LAB = R/"labels_dorn_corrected"; NB = 10_000
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8"))); LG = ["java", "python", "cuda"]; SC = {"original": "c0_original", "mask": "c1_mask", "shuffle": "c2_shuffle"}; MD = {"Qwen2.5-VL-7B": "qwen", "Gemma4-12B": "gemma4"}
lab = [r for r in rd(LAB/"rq2_pairs_3000_seed42.csv") if r["human_preference"] in (r["snippet_i"], r["snippet_j"])]; n = len(lab); assert n == 2938
ids, grp = {}, {}
for r in rd(LAB/"snippets_552_with_human_ratings.csv"): grp[r["rq0_id"]] = ids.setdefault((r["language"], " ".join(r["raw_code"].split())), len(ids))
rng = np.random.default_rng(777); W = {}; IX = {l: np.array([k for k, r in enumerate(lab) if r["language"] == l]) for l in LG}
for l in LG:
    a = [grp[lab[k]["snippet_i"]] for k in IX[l]]; b = [grp[lab[k]["snippet_j"]] for k in IX[l]]; u = {g: t for t, g in enumerate(sorted(set(a + b)))}; G = len(u); C = np.zeros((NB, G)); D = rng.integers(0, G, (NB, G)); np.add.at(C, (np.arange(NB)[:, None], D), 1)
    ga, gb = np.array([u[x] for x in a]), np.array([u[x] for x in b]); W[l] = np.where(ga == gb, C[:, ga], C[:, ga]*C[:, gb])
def stat(num, den):
    o = {l: (num[IX[l]].sum()/den[IX[l]].sum(), (W[l] @ num[IX[l]])/(W[l] @ den[IX[l]])) for l in LG}; o["equal_weight_mean"] = (sum(o[l][0] for l in LG)/3, sum(o[l][1] for l in LG)/3); return o
def pv(x): return min(1, 2*(min((x <= 0).sum(), (x >= 0).sum()) + 1)/(len(x) + 1))
def holm(d):
    run, out = 0, {}
    for k, (name, p) in enumerate(sorted(d.items(), key=lambda t: t[1])): run = max(run, min(1, (len(d) - k)*p)); out[name] = run
    return out
bad, wide, sig = [], 0, 0; acc = {(r["model"], r["rule"], r["screen"], r["language"]): r for r in rd(RUN/"analysis/e10_scoring_sensitivity.csv")}; tst = {(r["model"], r["rule"], r["family"], r["comparison"], r["language"]): r for r in rd(RUN/"analysis/e10_statistical_tests.csv")}; cnt = {(r["model"], r["screen"], r["language"]): r for r in rd(RUN/"analysis/e10_tie_missing_counts.csv")}; seen = 0
def cmp(row, col, v, tol, what):
    if abs(float(row[col]) - v) > tol: bad.append((what, col, row[col], v))
for m, key in MD.items():
    T, CA = {}, {}
    for s, stem in SC.items():
        X = {}
        for line in open(RAW/f"{key}__{stem}.jsonl"): j = json.loads(line); X[j["pair_id"], j["order"]] = j
        num = {k: np.zeros(n) for k in "tie miss right wrong pf1 pf2 mx ok okc".split()}
        for k, r in enumerate(lab):
            a, b = X[r["protocol_pair_id"], "AB"], X[r["protocol_pair_id"], "BA"]; assert a["snippet_first"] == b["snippet_second"] == r["snippet_i"]; pa, pb = a["effective_margin"], b["effective_margin"]; nil = lambda v: v is None or not math.isfinite(v)
            if nil(pa) or nil(pb): num["miss"][k] = 1
            elif pa == pb: num["tie"][k] = 1
            else: num["right" if (pa > pb) == (r["human_preference"] == r["snippet_i"]) else "wrong"][k] = 1
            v = []
            for z in (a, b):
                t = z["raw_output"].strip(); one = re.fullmatch(r"FINAL_VERDICT:\s*([AB])", t); num["pf1"][k] += one is None; num["pf2"][k] += re.search(r"FINAL_VERDICT:\s*[AB]\b", t) is None; num["mx"][k] += z["reached_max_new_tokens"]; v.append(one and z["snippet_first" if one[1] == "A" else "snippet_second"])
            num["ok"][k] = v[0] is not None and v[0] == v[1]; num["okc"][k] = num["ok"][k] and v[0] == r["human_preference"]
        T[s] = num; CA[s] = stat(num["okc"], num["ok"])
        for l in LG + ["all"]:
            q = slice(None) if l == "all" else IX[l]; r = cnt[m, s, l]
            for c, v in (("exact_tie_c0", "tie"), ("missing_margin_pairs", "miss"), ("correct", "right"), ("wrong", "wrong"), ("parse_failure_calls_single_line", "pf1"), ("parse_failure_calls_last_verdict", "pf2"), ("max_new_tokens_calls", "mx")): cmp(r, c, num[v][q].sum(), 0, (m, s, l)); seen += 1
    for rule, (t, z) in {"A": (.5, .5), "B": (0, 0), "C": (.5, 0), "D": (0, 0)}.items():
        V, E = {}, {}
        for s, q in T.items(): va = q["right"] + q["wrong"]; den = va if rule == "D" else np.ones(n); V[s], E[s] = stat(q["right"] + t*q["tie"] + z*q["miss"], den), stat(.5*va + t*q["tie"] + z*q["miss"], den)
        for l in [*LG, "equal_weight_mean"]:
            for s in SC:
                r = acc[m, rule, s, l]; cmp(r, "accuracy_pct", 100*V[s][l][0], 1e-9, (m, rule, s, l)); cmp(r, "random_direction_pct", 100*E[s][l][0], 1e-9, (m, rule, s, l)); q = 100*np.percentile(V[s][l][1], [2.5, 97.5]); wide = max(wide, abs(q[0] - float(r["lo_pct"])), abs(q[1] - float(r["hi_pct"]))); seen += 2
            fam = {"screen contrast": {f"{a} - {b}": (V[a][l][0] - V[b][l][0], V[a][l][1] - V[b][l][1]) for a, b in (("mask", "original"), ("shuffle", "original"), ("mask", "shuffle"))},
                   "against 50%": {**{f"{s} vs 50%": (V[s][l][0] - .5, V[s][l][1] - .5) for s in SC}, **{f"cond {s}": (CA[s][l][0] - .5, CA[s][l][1] - .5) for s in SC}},
                   "against random direction": {**{f"{s} vs random direction": (V[s][l][0] - E[s][l][0], V[s][l][1] - E[s][l][1]) for s in SC}, **{f"cond {s}": (CA[s][l][0] - .5, CA[s][l][1] - .5) for s in SC}}}
            for f, d in fam.items():
                h = holm({k: pv(v[1]) for k, v in d.items()})
                for k, (p, b) in d.items():
                    if k.startswith("cond"): continue
                    r = tst[m, rule, f, k, l]; cmp(r, "difference_pp", 100*p, 1e-9, (m, rule, f, k, l)); q = 100*np.percentile(b, [2.5, 97.5]); wide = max(wide, abs(q[0] - float(r["lo_pp"])), abs(q[1] - float(r["hi_pp"]))); seen += 1
                    if (h[k] < .05) != (float(r["holm_p"]) < .05): sig += 1; print("significance at 0.05 depends on the seed:", (m, rule, f, k, l), "Holm p", round(float(r["holm_p"]), 4), "vs", round(h[k], 4))
print(f"counts and estimates compared {seen}, different {len(bad)}; largest interval difference {wide:.2f} pp; Holm decisions that differ {sig}"); print(*bad[:10], sep="\n"); print("E16_E10_CHECK_OK" if not bad else "E16_E10_CHECK_DIFF")
