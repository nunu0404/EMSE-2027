#!/usr/bin/env python3
"""Independent recount of the G1 and Java results from the raw call files. Shares no code with g1_analyze.py or
j_analyze.py: verdicts are parsed again from raw_output, outcomes rebuilt from the snippet order, the bootstrap is a
separate implementation with another seed. Point values must agree exactly, interval bounds and p within Monte Carlo error.
usage: recount_gpu.py <G1 analysis dir> <Java analysis dir> <out dir>"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]
G, J, O = map(Path, sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True)
B, SEED = 10000, 777
LINE = re.compile(r"FINAL_VERDICT:\s*([AB])")
def parse(raw, how):
    if how == "strict":
        m = re.fullmatch(r"FINAL_VERDICT:\s*([AB])", raw.strip()); return m and m.group(1)
    m = LINE.findall(raw); return m[-1] if m else None
def load(f, key):
    d = {}
    for l in open(f):
        r = json.loads(l); d.setdefault(key(r), {})[r["order"]] = r
    return d
def outcome(two, how):
    w = []
    for o in ("AB", "BA"):
        r = two[o]; v = parse(r["raw_output"], how)
        w.append(None if v is None else r["snippet_first"] if v == "A" else r["snippet_second"])
    return w[0] if w[0] is not None and w[0] == w[1] else None
rows, bad = [], []
def check(name, mine, theirs, tol):
    d = abs(mine - float(theirs)); ok = d <= tol
    rows.append([name, f"{mine:.6f}", f"{float(theirs):.6f}", f"{d:.2e}", tol, "OK" if ok else "DIFF"]); ok or bad.append(name)
def pval(x): return min(1, 2 * min((x <= 0).sum() + 1, (x >= 0).sum() + 1) / (len(x) + 1))
def weights(rng, names, a, b):
    idx = {s: k for k, s in enumerate(names)}; ia = np.array([idx[s] for s in a]); ib = np.array([idx[s] for s in b])
    m = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=B).astype(float)
    return m[:, ia] * m[:, ib]
# ---- G1
pairs = list(csv.DictReader(open(R / "calls/g1_pairs.csv"))); langs = sorted({p["language"] for p in pairs})
rng = np.random.default_rng(SEED); W, sel = {}, {}
for g in langs:
    q = [p for p in pairs if p["language"] == g]; sel[g] = np.array([k for k, p in enumerate(pairs) if p["language"] == g])
    W[g] = weights(rng, sorted({s for p in q for s in (p["snippet_i"], p["snippet_j"])}), [p["snippet_i"] for p in q], [p["snippet_j"] for p in q])
def lm(v): return np.mean([v[sel[g]].mean() for g in langs])
def boot(v): return np.mean([(W[g] @ v[sel[g]]) / W[g].sum(1) for g in langs], axis=0)
cmp_ = {(r["parser"], r["model"], r["comparison"]): r for r in csv.DictReader(open(G / "comparisons.csv"))}
nc = {(r["parser"], r["model"], r["contrast"]): r for r in csv.DictReader(open(G / "named_contrasts.csv"))}
for m in ("qwen", "gemma4"):
    main = load(R / f"raw/{m}__g1_main.jsonl", lambda r: (r["prompt"], r["width"], r["pair_id"]))
    rep = load(R / f"raw/{m}__g1_rep_p0w80_s20261222.jsonl", lambda r: r["pair_id"])
    f1 = R / f"raw/{m}__g1_rep_p1w80_s20261224.jsonl"
    rep1 = load(f1, lambda r: r["pair_id"]) if f1.exists() else None
    for how in ("strict", "last"):
        o = {(p, w): [outcome(main[(p, w, x["pair"])], how) for x in pairs] for p in ("P0", "P1") for w in (80, 60)}
        o["rep"] = [outcome(rep[x["pair"]], how) for x in pairs]
        comps = {"width_P0": (("P0", 80), ("P0", 60)), "width_P1": (("P1", 80), ("P1", 60)), "prompt_w80": (("P0", 80), ("P1", 80)),
                 "prompt_w60": (("P0", 60), ("P1", 60)), "repeat_P0w80_main_vs_rep22": (("P0", 80), "rep")}
        if rep1:
            o["rep1"] = [outcome(rep1[x["pair"]], how) for x in pairs]
            k = [c for (p_, m_, c) in cmp_ if p_ == how and m_ == m and "repeat_P1" in c]
            if k: comps[k[0]] = (("P1", 80), "rep1")
        ch = {}
        for c, (a, b) in comps.items():
            v = np.array([x != y for x, y in zip(o[a], o[b])], float); ch[c] = v; t = cmp_[(how, m, c)]; n = f"G1 {how} {m} {c}"
            check(n + " changed pairs", v.sum(), t["outcome_changed"], 0); check(n + " rate", lm(v), t["change_rate_langmean"], 1e-9)
            bo = [(x, y) for x, y in zip(o[a], o[b]) if x and y]
            check(n + " accepted twice", len(bo), t["both_accepted"], 0); check(n + " reversals", sum(x != y for x, y in bo), t["reversals"], 0)
            lo, hi = np.percentile(boot(v), [2.5, 97.5]); check(n + " ci_lo", lo, t["change_ci_lo"], .006); check(n + " ci_hi", hi, t["change_ci_hi"], .006)
        for c, d in (("P0 width-change - P0 repeat-change", ch["width_P0"] - ch["repeat_P0w80_main_vs_rep22"]), ("P1 width-change - P0 width-change", ch["width_P1"] - ch["width_P0"])):
            t = nc[(how, m, c)]; b = boot(d); lo, hi = np.percentile(b, [2.5, 97.5]); n = f"W {how} {m} {c}"
            check(n, lm(d), t["diff"], 1e-9); check(n + " ci_lo", lo, t["ci_lo"], .006); check(n + " ci_hi", hi, t["ci_hi"], .006); check(n + " p", pval(b), t["p_raw"], .03)
# ---- Java
sc = list(csv.DictReader(open(R / "analysis/J1_samples/scoring_ONLY/java_pairs_scoring.csv")))
elig = sorted(r["snippet"] for r in csv.DictReader(open(R / "analysis/J0_candidates/java_eligible_snippets.csv"))); assert len(elig) == 421
w = weights(rng, elig, [r["snippet_i"] for r in sc], [r["snippet_j"] for r in sc])
S = {"full_eligible": np.array([r["in_full"] == "True" for r in sc]), "control": np.array([r["in_control"] == "True" for r in sc])}
cells = {(r["parser"], r["model"], r["sample"], r["arm"]): r for r in csv.DictReader(open(J / "cells.csv")) if r["subset"] == "all"}
dd = {(r["parser"], r["model"]): r for r in csv.DictReader(open(J / "diff_in_diff.csv")) if r["subset"] == "all" and r["metric"] == "E_overall_correct"}
df = {(r["parser"], r["model"], r["sample"]): r for r in csv.DictReader(open(J / "differences.csv")) if r["subset"] == "all" and r["metric"] == "E_overall_correct" and r["kind"] == "image - text"}
for m in ("qwen", "gemma4"):
    d = {a: load(R / f"raw/{m}__java_{a}.jsonl", lambda r: r["pair_id"]) for a in ("text", "image")}
    for how in ("strict", "last"):
        E = {}
        for a in d:
            win = [outcome(d[a][r["pair_id"]], how) for r in sc]
            acc = np.array([x is not None for x in win], float); E[a] = np.array([x == r["human_preference"] for x, r in zip(win, sc)], float)
            c = []
            for r in sc:
                x = d[a][r["pair_id"]]; k = "effective_margin"; s = {r["snippet_i"]: 0., r["snippet_j"]: 0.}
                for z in ("AB", "BA"):
                    if x[z][k] is None: s = None; break
                    s[x[z]["snippet_first"]] += x[z][k]; s[x[z]["snippet_second"]] -= x[z][k]
                q = r["human_preference"]; other = r["snippet_j"] if q == r["snippet_i"] else r["snippet_i"]
                c.append(float(s is not None and s[q] > s[other]))
            c = np.array(c)
            for sn, ms in S.items():
                t = cells[(how, m, sn, a)]; n = f"J {how} {m} {sn} {a}"
                check(n + " accepted", acc[ms].sum(), t["accepted"], 0); check(n + " E", E[a][ms].mean(), t["E_overall_correct"], 1e-9)
                check(n + " D", c[ms].mean(), t["D_score_average"], 1e-9)
        x = E["image"] - E["text"]; bt = {}
        for sn, ms in S.items():
            bt[sn] = (w[:, ms] @ x[ms]) / w[:, ms].sum(1); t = df[(how, m, sn)]; lo, hi = np.percentile(bt[sn], [2.5, 97.5]); n = f"J {how} {m} {sn} image-text E"
            check(n, x[ms].mean(), t["diff"], 1e-9); check(n + " ci_lo", lo, t["ci_lo"], .006); check(n + " ci_hi", hi, t["ci_hi"], .006)
        b = bt["full_eligible"] - bt["control"]; t = dd[(how, m)]; lo, hi = np.percentile(b, [2.5, 97.5]); n = f"J {how} {m} difference of differences"
        check(n, x[S["full_eligible"]].mean() - x[S["control"]].mean(), t["diff_in_diff"], 1e-9)
        check(n + " ci_lo", lo, t["ci_lo"], .006); check(n + " ci_hi", hi, t["ci_hi"], .006); check(n + " p", pval(b), t["p_raw"], .03)
with open(O / "recount_gpu.csv", "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows([["quantity", "recount", "analysis", "abs_difference", "tolerance", "result"]] + rows)
exact = [float(r[3]) for r in rows if r[4] in (0, 1e-9)]; mc = [float(r[3]) for r in rows if r[4] == .006]
print(f"{len(rows)} quantities; point values max |d| {max(exact):.1e} (n={len(exact)}); interval bounds max |d| {100*max(mc):.2f} pp (n={len(mc)})")
print("DIFF:", bad); print("RECOUNT_OK" if not bad else "RECOUNT_DIFF")
