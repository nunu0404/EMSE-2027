#!/usr/bin/env python3
"""Independent check of the main numbers of E14 A05, A10, A11, A12. Separate code: reads the raw call files,
label files, render metadata and E9 transcript scores directly with the standard library (+ numpy for means);
does not import a05_a12_lib, the E7/E9/E13 analysis code or pandas. Point values only (intervals are not re-drawn).
Prints E14_CHECK_A05_A12_OK when every compared number agrees (counts exactly, rates within 1e-9)."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
X = Path(_REPRO_ROOT + "")
A = X / "E14_cpu_reanalyses/runs/20261220_main/analysis"
G = X / "E7_rq2_fullgrid_gemma4/runs"
RAW = {"Qwen2.5-VL-7B": (G / "20261217_other_models/raw_qwen", "qwen"), "Gemma4-12B": (G / "20261217_other_models/raw_gemma4", "gemma4"),
       "Gemma-3-12B": (G / "20261217_other_models/raw_gemma", "gemma"), "Qwen3-VL-8B": (G / "20261219_qwen3_24gb/raw", "qwen3"),
       "InternVL3.5-8B": (G / "20261217_other_models/raw_internvl3_5", "internvl3_5")}
FILES = {"base": "c07__monokai_dark__fs20__wrap80__lnon", "w60": "c08__monokai_dark__fs20__wrap60__lnon", "s1": "c14__gaussian_sigma_1",
         "s2": "c15__gaussian_sigma_2", "s4": "c16__gaussian_sigma_4", "friendly": "c10__friendly_light__fs20__wrap80__lnon",
         "mono": "c11__mono_light__fs20__wrap80__lnon"}
n_cmp, bad = 0, []


def eq(name, a, b, tol=1e-9):
    global n_cmp
    n_cmp += 1
    try:
        ok = abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        ok = a == b
    if not ok:
        bad.append(f"{name}: recomputed {a} vs reported {b}")


def rd(p):
    with open(p, newline="") as h:
        return list(csv.DictReader(h))


labels = {r["protocol_pair_id"]: r for r in rd(X / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv")}


def grid(model, c, parser):
    """pair -> (lang, i, j, chosen AB, chosen BA, margin AB, margin BA) for label-file pairs."""
    d, key = RAW[model]
    out = defaultdict(dict)
    for line in open(d / f"{key}__{FILES[c]}.jsonl"):
        r = json.loads(line)
        if r["pair_id"] not in labels:
            continue
        v = r[parser + "_choice"]
        ch = r["snippet_first"] if v == "A" else (r["snippet_second"] if v == "B" else None)
        out[r["pair_id"]][r["order"]] = (ch, r["effective_margin"], r["snippet_first"], r["snippet_second"], r["language"])
    return out


def verdicts(g):
    res = {}
    for p, o in g.items():
        ab, ba = o["AB"], o["BA"]
        acc = ab[0] is not None and ab[0] == ba[0]
        lab = labels[p]
        c = ((ab[1] if ab[1] is not None else np.nan) - (ba[1] if ba[1] is not None else np.nan)) / 2
        c = 0.0 if np.isnan(c) else c
        gold_i = lab["human_preference"] == lab["snippet_i"]
        d = 0.5 if c == 0 else float((c > 0) == gold_i)
        st = ("correct" if ab[0] == lab["human_preference"] else "wrong") if acc else "deferred"
        res[p] = dict(acc=acc, ch=ab[0] if acc else None, st=st, d=d, lang=ab[4], i=ab[2], j=ab[3], c=c)
    return res


def lmean(res, f, sub=None):
    vals = []
    for l in ("java", "python", "cuda"):
        v = [f(r) for p, r in res.items() if r["lang"] == l and (sub is None or sub(p))]
        vals.append(np.mean(v))
    return float(np.mean(vals))


# ------------------------------------------------------------ A05
H = {(r["model"], r["parser"]): r for r in rd(A / "A05/headline_sigma4.csv")}
V = {}
for m in RAW:
    for parser in ("strict", "lenient"):
        b, s = verdicts(grid(m, "base", parser)), verdicts(grid(m, "s4", parser))
        assert len(b) == len(s) == 2938
        V[(m, parser, "base")], V[(m, parser, "s4")] = b, s
        h = H[(m, parser)]
        eq(f"A05 dD {m} {parser}", 100 * (lmean(s, lambda r: r["d"]) - lmean(b, lambda r: r["d"])), h["dD_pp"])
        eq(f"A05 dE {m} {parser}", 100 * (lmean(s, lambda r: r["st"] == "correct") - lmean(b, lambda r: r["st"] == "correct")), h["dE_pp"])
        ct = []
        for l in ("java", "python", "cuda"):
            cv = [np.mean([r["acc"] for r in z.values() if r["lang"] == l]) for z in (b, s)]
            kk = [np.mean([r["st"] == "correct" for r in z.values() if r["lang"] == l and r["acc"]]) for z in (b, s)]
            ct.append((cv[1] - cv[0]) * (kk[0] + kk[1]) / 2)
        eq(f"A05 coverage term {m} {parser}", 100 * np.mean(ct), h["dE_coverage_term_pp"])
        dd = sum(b[p]["st"] == "deferred" and s[p]["st"] == "correct" for p in b) - sum(b[p]["st"] == "correct" and s[p]["st"] == "deferred" for p in b)
        dw = sum(b[p]["st"] == "wrong" and s[p]["st"] == "correct" for p in b) - sum(b[p]["st"] == "correct" and s[p]["st"] == "wrong" for p in b)
        eq(f"A05 net via deferral {m} {parser}", dd, h["net_via_deferral"]); eq(f"A05 net via wrong {m} {parser}", dw, h["net_via_wrong"])
# legibility link: counts and point delta of min F1 among reversed pairs (sigma 4)
F1 = {}
for nm, p in (("Gemma4-12B", X / "E9_self_legibility/runs/20261218_main/analysis_dornfix/transcript_level.csv"),
              ("InternVL3.5-8B", X / "E9_self_legibility/runs/20261219_internvl3_5/analysis_dornfix/transcript_level.csv")):
    csv.field_size_limit(10 ** 9)
    F1[nm] = {(r["rq0_id"], int(r["sigma_px"])): float(r["token_f1"]) for r in rd(p) if r["model"] == nm}
SUM = {r["verdicts"]: r for r in rd(A / "A05/legibility_summary_sigma4.csv")}
AS = {(r["verdicts"], r["group"]): r for r in rd(A / "A05/legibility_acceptance_groups.csv") if r["to_sigma_px"] == "4"}
for lab, m in (("Gemma4-12B (grid 48 GB)", "Gemma4-12B"), ("InternVL3.5-8B (grid 48 GB)", "InternVL3.5-8B")):
    b, s = V[(m, "lenient", "base")], V[(m, "lenient", "s4")]
    rev = [p for p in b if b[p]["acc"] and s[p]["acc"] and b[p]["ch"] != s[p]["ch"]]
    eq(f"A05 reversed {lab}", len(rev), SUM[lab]["both_accepted_reversed"])
    eq(f"A05 newly deferred {lab}", sum(b[p]["acc"] and not s[p]["acc"] for p in b), SUM[lab]["newly_deferred"])
    eq(f"A05 correct sigma4 {lab}", sum(s[p]["st"] == "correct" for p in s), SUM[lab]["correct_sigma4"])
    mf = lambda p, sg: min(F1[m][(labels[p]["snippet_i"], sg)], F1[m][(labels[p]["snippet_j"], sg)])  # noqa: E731
    rs = set(rev)
    eq(f"A05 delta min F1 reversed {lab}", float(np.mean([np.mean([mf(p, 4) - mf(p, 0) for p in rs if b[p]["lang"] == l]) for l in ("java", "python", "cuda")])),
       AS[(lab, "both_accepted_reversed")]["delta_min_f1"], 1e-12)

# ------------------------------------------------------------ A10
meta = rd(X / "original_archive/data/render_metadata/grid_render_metadata.csv")
cr = {(r["condition"], r["rq0_id"]): int(r["continuation_rows"]) for r in meta}
wd = {(r["condition"], r["rq0_id"]): int(r["image_width"]) for r in meta}
ids = sorted({r["rq0_id"] for r in meta}); lang = {r["rq0_id"]: r["language"] for r in meta}
B80, B60 = "monokai_dark__fs20__wrap80__lnon", "monokai_dark__fs20__wrap60__lnon"
eq("A10 width diff 20px", {wd[(B80, i)] - wd[(B60, i)] for i in ids}, {240})
eq("A10 width diff 24px", {wd[("monokai_dark__fs24__wrap80__lnon", i)] - wd[("monokai_dark__fs24__wrap60__lnon", i)] for i in ids}, {280})
eq("A10 gain rows %", round(100 * np.mean([cr[(B60, i)] > cr[(B80, i)] for i in ids]), 1), 80.6)
eq("A10 softwrap80 %", round(100 * np.mean([cr[(B80, i)] > 0 for i in ids]), 1), 46.9)
eq("A10 softwrap80 CUDA %", round(100 * np.mean([cr[(B80, i)] > 0 for i in ids if lang[i] == "cuda"]), 1), 74.2)
WR = {(r["model"], r["parser"], r["contrast_set"], r["population"], r["subset"]): r for r in rd(A / "A10/wrap_reversals_by_subset.csv")}
DR = {(r["model"], r["parser"], r["contrast_set"], r["population"]): r for r in rd(A / "A10/wrap_reversal_direction.csv")}
for m in RAW:
    for parser in ("strict", "lenient"):
        b = V[(m, parser, "base")] if (m, parser, "base") in V else verdicts(grid(m, "base", parser))
        w = verdicts(grid(m, "w60", parser))
        cnt = defaultdict(lambda: [0, 0]); dirc = [0, 0]
        for p in b:
            ai = cr[(B60, b[p]["i"])] - cr[(B80, b[p]["i"])]; aj = cr[(B60, b[p]["j"])] - cr[(B80, b[p]["j"])]
            if not (b[p]["acc"] and w[p]["acc"]):
                continue
            r_ = b[p]["ch"] != w[p]["ch"]
            sub = "canvas_only" if ai == 0 and aj == 0 else "rows_added"
            for k in ("all", sub):
                cnt[k][0] += r_; cnt[k][1] += 1
            if r_ and ai != aj:
                dirc[1] += 1; dirc[0] += w[p]["ch"] == (b[p]["i"] if ai < aj else b[p]["j"])
        for k, (n, d) in cnt.items():
            r = WR[(m, parser, "wrap_anchored", "all_pairs", k)]
            eq(f"A10 reversals {m} {parser} {k}", n, r["reversals"]); eq(f"A10 jointly accepted {m} {parser} {k}", d, r["jointly_accepted"])
        r = DR[(m, parser, "wrap_anchored", "all_pairs")]
        eq(f"A10 direction {m} {parser}", dirc[0], r["reversed_toward_fewer_added"]); eq(f"A10 direction n {m} {parser}", dirc[1], r["reversed_with_unequal_added_rows"])

# ------------------------------------------------------------ A11
E13 = X / "E13_frontier_api/runs/20261219_api3"
gold = {r["protocol_pair_id"] for r in rd(X / "labels_dorn_corrected/E2_scoring_ONLY.csv")}
design = {}
for line in open(E13 / "calls/e13_calls.jsonl"):
    mm = json.loads(line)["meta"]
    if mm["condition"] == "base" and mm["order"] == "AB" and mm["pair"] in gold:
        design[mm["pair"]] = (mm["first"], mm["second"], mm["language"])
assert len(design) == 883
RV = {(r["key"], r["parser"], r["contrast"], r["measure"]): r for r in rd(A / "A11/reversals_and_flips.csv")}


def acc_choice(o):
    a, b = o.get("AB"), o.get("BA")
    return a if (a is not None and a == b) else None


for key in ("opus55", "haiku55", "sol62"):
    for parser in ("lenient", "strict"):
        ch = defaultdict(dict)
        for line in open(E13 / f"raw/{key}.jsonl"):
            r = json.loads(line)
            if r["pair"] in design:
                ch[r["condition"]][(r["pair"], r["order"])] = r[f"{parser}_snippet"]
        for tgt in ("wrap60", "blur4", "repeat"):
            n = d = 0
            for p in design:
                x = acc_choice({o: ch["base"].get((p, o)) for o in ("AB", "BA")}); y = acc_choice({o: ch[tgt].get((p, o)) for o in ("AB", "BA")})
                if x is not None and y is not None:
                    d += 1; n += x != y
            r = RV[(key, parser, f"base->{tgt}", "reversal_among_jointly_accepted")]
            eq(f"A11 {key} {parser} {tgt} reversals", n, r["count"]); eq(f"A11 {key} {parser} {tgt} denominator", d, r["denominator"])
und = {frozenset(v[:2]): p for p, v in design.items()}


def grid_design(d, key, stem, parser):
    out = defaultdict(dict)
    for line in open(d / f"{key}__{stem}.jsonl"):
        r = json.loads(line)
        p = und.get(frozenset((r["snippet_first"], r["snippet_second"])))
        if p is None:
            continue
        v = r[parser + "_choice"]
        out[p][r["order"]] = r["snippet_first"] if v == "A" else (r["snippet_second"] if v == "B" else None)
    return {p: acc_choice(o) for p, o in out.items()}


for m, (d, key) in RAW.items():
    for tgt, stem in (("wrap60", FILES["w60"]), ("blur4", FILES["s4"])):
        x, y = grid_design(d, key, FILES["base"], "lenient"), grid_design(d, key, stem, "lenient")
        n = sum(x[p] is not None and y.get(p) is not None and x[p] != y[p] for p in x); dn = sum(x[p] is not None and y.get(p) is not None for p in x)
        r = RV[(key, "lenient", f"gridbase->{tgt}", "reversal_among_jointly_accepted")]
        eq(f"A11 {m} {tgt} reversals", n, r["count"]); eq(f"A11 {m} {tgt} denominator", dn, r["denominator"])
x = grid_design(RAW["Gemma4-12B"][0], "gemma4", FILES["base"], "lenient"); y = grid_design(G / "20261217_main/raw", "gemma4", FILES["base"], "lenient")
r = RV[("gemma4", "lenient", "crosshw 48GB vs 24GB: gbase", "reversal_among_jointly_accepted")]
eq("A11 Gemma4 cross-hw reversals", sum(x[p] is not None and y[p] is not None and x[p] != y[p] for p in x), r["count"])
same = tot = 0
for f in sorted((G / "20261217_other_models/raw_gemma4").glob("gemma4__c*__*.jsonl")):
    o24 = {json.loads(l)["call_id"]: json.loads(l)["raw_output"] for l in open(G / "20261217_main/raw" / f.name)}
    for l in open(f):
        r = json.loads(l); tot += 1; same += r["raw_output"] == o24[r["call_id"]]
hw = rd(A / "A11/gemma4_crosshardware_raw_identity.csv")[0]
eq("A11 Gemma4 identical raw outputs", same, hw["identical_raw_output"]); eq("A11 Gemma4 calls", tot, hw["calls"])

# ------------------------------------------------------------ A12
JA = {(r["model"], r["parser"], r["condition"], r["policy"]): r for r in rd(A / "A12/accepted_set_jaccard.csv")}
for m in RAW:
    for parser in ("strict", "lenient"):
        b, s = V[(m, parser, "base")], verdicts(grid(m, "s1", parser))
        A_, B_ = {p for p in b if b[p]["acc"]}, {p for p in s if s[p]["acc"]}
        eq(f"A12 Jaccard strict {m} {parser}", len(A_ & B_) / len(A_ | B_), JA[(m, parser, "gaussian_sigma_1", "strict")]["jaccard_pairs"])
        # margin policy matched to the baseline strict count per language
        def top(res, kl):
            keep = set()
            for l in ("java", "python", "cuda"):
                ps = sorted([p for p in res if res[p]["lang"] == l])
                ps = sorted(ps, key=lambda p: -abs(res[p]["c"]))   # stable: pair id order among equal |c|
                keep |= {p for p in ps[:kl[l]] if res[p]["c"] != 0}
            return keep
        kl = {l: sum(b[p]["acc"] for p in b if b[p]["lang"] == l) for l in ("java", "python", "cuda")}
        MA, MB = top(b, kl), top(s, kl)
        eq(f"A12 Jaccard margin matched {m} {parser}", len(MA & MB) / len(MA | MB), JA[(m, parser, "gaussian_sigma_1", "margin_top_matched")]["jaccard_pairs"])
GA = {(r["model"], r["parser"]): r for r in rd(A / "A12/brown_rq2a_gain.csv")}
E12 = X / "E12_brown_comparisons/runs"
NM = {"qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B", "gemma4": "Gemma4-12B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
for run in ("20261218_main", "20261219_three_models"):
    rows = rd(E12 / run / "analysis/pair_outcomes.csv")
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["parser"])].append(r)
    for (mk, parser), rr in by.items():
        rc = np.mean([(1.0 if r["agree"] == "True" else 0.0) if r["category"] == "same_method" else 0.5 for r in rr])
        h = np.mean([0.5 if r["score_status"] == "tie" else float(r["score_agree"] == "True") for r in rr])
        e = np.mean([0.0 if r["score_status"] == "tie" else float(r["score_agree"] == "True") for r in rr])
        g = GA[(NM[mk], parser)]
        eq(f"A12 gain ties half {mk} {parser}", 100 * (h - rc), g["gain_ties_half_pp"]); eq(f"A12 gain ties error {mk} {parser}", 100 * (e - rc), g["gain_ties_error_pp"])

print(f"compared {n_cmp} numbers; mismatches {len(bad)}")
for b_ in bad:
    print("  MISMATCH", b_)
print("E14_CHECK_A05_A12_OK" if not bad else "E14_CHECK_A05_A12_FAILED")
