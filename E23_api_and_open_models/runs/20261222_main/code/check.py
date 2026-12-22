#!/usr/bin/env python3
"""Second count of analysis/pair_outcomes_api_and_open.csv from the raw outputs: standard library and numpy, own verdict patterns, own label mapping, own source groups, other bootstrap seed.
Also compares with the stored E21 and E14 A11 counts. Prints E23_CHECK_OK."""
import csv, json, re, sys
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parents[1]; R = RUN.parents[2]; L = ["java", "python", "cuda"]; E7 = R / "E7_rq2_fullgrid_gemma4/runs"; E15 = [p for p in (R / "E15_supplement", R / "E15_r12_supplement") if p.is_dir()][0] / "runs/20261221_main/raw"
PAT = {"last-verdict": lambda t: (re.findall(r"FINAL_VERDICT:\s*([AB])\b", t) or [None])[-1], "single-line": lambda t: (lambda m: m and m.group(1))(re.fullmatch(r"FINAL_VERDICT: ([AB])", t.strip()))}
def rd(p): return csv.DictReader(open(p, encoding="utf-8"))
grp = {}; grp_no = {}
for r in rd(R / "labels_dorn_corrected/snippets_552_with_human_ratings.csv"): grp[r["rq0_id"]] = grp_no.setdefault((r["language"], " ".join(r["raw_code"].split())), len(grp_no))
pairs = {}
for r in rd(R / "labels_dorn_corrected/E2_scoring_ONLY.csv"): pairs[r["protocol_pair_id"]] = None
def js(p): return map(json.loads, open(p))
info = {}
for r in js(R / "E13_frontier_api/runs/20261219_api3/raw/sol62.jsonl"): info.setdefault(r["pair"], (r["language"], frozenset((r["first"], r["second"]))))
assert set(info) == set(pairs) and len(info) == 883; ids = sorted(info, key=lambda p: (L.index(info[p][0]), p)); pos = {info[p][1]: k for k, p in enumerate(ids)}; lang = np.array([info[p][0] for p in ids])
def tab(rows, how):
    """rows of (first, second, letter printed before the first, raw output)"""
    got = [dict() for _ in ids]
    for a, b, fl, raw in rows:
        k = pos.get(frozenset((a, b)))
        if k is None: continue
        v = PAT[how](raw or ""); assert a not in got[k]; got[k][a] = None if v is None else (a if v == fl else b)
    assert all(len(g) == 2 for g in got); return [x if x is not None and x == y else None for x, y in (g.values() for g in got)]
rng = np.random.default_rng(777); draws = []
for l in L:
    ix = np.flatnonzero(lang == l); g = np.array([[grp[s] for s in info[ids[k]][1]] * (3 - len(info[ids[k]][1])) for k in ix])[:, :2]; u, inv = np.unique(g, return_inverse=True); inv = inv.reshape(g.shape); c = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), 10000).astype(float); draws.append((ix, c[:, inv[:, 0]] * np.where(inv[:, 0] == inv[:, 1], 1, c[:, inv[:, 1]])))
def boot(u, d, mean):
    q = [(w @ u[ix], w @ d[ix]) for ix, w in draws if d[ix].any()]
    with np.errstate(all="ignore"): return np.nanpercentile(100 * (np.mean([a / b for a, b in q], 0) if mean else sum(a for a, _ in q) / sum(b for _, b in q)), [2.5, 97.5])
A = {"Claude Opus 5.5": "opus55", "Claude Haiku 5.5": "haiku55", "GPT-6.2 Sol": "sol62"}; O = {"Qwen2.5-VL-7B": "qwen", "Qwen3-VL-8B": "qwen3", "Gemma-3-12B": "gemma", "Gemma4-12B": "gemma4", "InternVL3.5-8B": "internvl3_5"}; T, keep = {}, {}
for how in PAT:
    for n, k in A.items():
        rs = list(js(R / f"E13_frontier_api/runs/20261219_api3/raw/{k}.jsonl")); bad = {r["pair"] for r in rs if r["refusal"]}; keep[n] = np.array([p not in bad for p in ids]); c = {x: tab([(r["first"], r["second"], r["first_label"], r["raw_output"]) for r in rs if r["condition"] == x], how) for x in ("source", "base", "repeat", "wrap60", "blur4", "labelswap")}
        for x, y in (("source", "base"), ("base", "repeat"), ("base", "wrap60"), ("base", "blur4"), ("base", "labelswap")): T[n, how, f"{x} vs {y}"] = (c[x], c[y])
    for n, k in O.items():
        f = lambda rs: tab([(r["snippet_first"], r["snippet_second"], "A", r["raw_output"]) for r in rs], how); d = R / f"E1_text_vs_image/results/raw/{k}"
        T[n, how, "text vs image"] = tuple(f([r for o in ("AB", "BA") for r in js(d / f"{a}_{o}.jsonl")]) for a in ("text", "image")); g = E7 / ("20261219_qwen3_24gb/raw" if k == "qwen3" else f"20261217_other_models/raw_{k}")
        base, w60 = (f(js(g / f"{k}__{c}__monokai_dark__fs20__wrap{w}__lnon.jsonl")) for c, w in (("c07", 80), ("c08", 60))); T[n, how, "80 vs 60 columns"] = base, w60
        T[n, how, "identical request, two earlier runs"] = tab([(r["first"], r["second"], "A", r["raw_output"]) for r in js(R / f"E2_E6/E2/runs/20261217_p0_unchanged/raw/{k}__e2_calls.jsonl") if r["route"] == "image" and r["first_label"] == "A"], how), base
        T[n, how, "identical request repeated"] = (f([r for r in js(E15 / f"{k}__g1_main.jsonl") if (r["prompt"], r["width"]) == ("P0", 80)]) if k in ("qwen", "gemma4") else f(js(E15 / f"{k}__g1_rep_p0w80_s20261223.jsonl"))), f(js(E15 / f"{k}__g1_rep_p0w80_s20261222.jsonl"))
bad = 0; dev = 0; n = 0; out = {}
for r in rd(RUN / "analysis/pair_outcomes_api_and_open.csv"):
    a, b = T[r["model"], r["parser"], r["comparison"]]; k = np.ones(883, bool) if r["pairs"] == "all pairs" else keep[r["model"]]
    if r["scope"] in L: k = k & (lang == r["scope"])
    ch = np.array([x != y for x, y in zip(a, b)]); x, y = (np.array([v is not None for v in z]) for z in (a, b)); mine = [int((v & k).sum()) for v in (ch, ch & x & y, x & y, x & ~y, ~x & y)]; bad += mine != [int(r[c]) for c in ("changed", "reversed", "accepted_in_both", "entered_deferral", "left_deferral")]
    u, d = (ch, k) if r["measure"] != "reversed among accepted in both" else (ch & x & y, x & y); u = u.astype(float)
    if r["measure"].startswith("excess"): q = T[r["model"], r["parser"], "base vs repeat" if r["kind"] == "API" else "identical request repeated"]; u = u - np.array([s != t for s, t in zip(*q)])
    u, d = u * k, (d & k).astype(float); mean = r["scope"] == "language_mean"
    if r["estimate"] == "": bad += bool(d.any() and (not mean or all(d[lang == l].any() for l in L))); n += 1; out[r["model"], r["parser"], r["comparison"], r["pairs"], r["scope"], r["measure"]] = r; empty = globals().get("empty", 0) + 1; continue   # a language without a pair accepted in both
    e = 100 * (np.mean([u[lang == l].sum() / d[lang == l].sum() for l in L if d[lang == l].any()]) if mean else u.sum() / d.sum()); bad += abs(e - float(r["estimate"])) > 6e-5
    ci = boot(u, d, mean); dev = max(dev, abs(ci[0] - float(r["ci_low"])), abs(ci[1] - float(r["ci_high"]))) if r["scope"] in ("pooled", "language_mean") else dev; n += 1; out[r["model"], r["parser"], r["comparison"], r["pairs"], r["scope"], r["measure"]] = r
print("rows without a value (no pair accepted in both in a language):", globals().get("empty", 0)); print("rows", n, "different", bad, "| largest difference of an interval end with another seed (all languages): %.2f points" % dev)
E21 = R / "E21_text_layout/runs/20261222_main/analysis/e21_outcome_changes.csv"; h = list(rd(E21)); want = {r["model"]: int(float(r["n"])) for r in h if r["parser"] == "strict" and r["contrast"] == "T0 vs I" and r["quantity"] == "outcome changed"}
mine = {m: int(out[m, "single-line", "text vs image", "all pairs", "pooled", "outcome changed"]["changed"]) for m in O}; print("E21 T0 vs I", want, "here", mine); bad += want != mine
a11 = list(rd(R / "E14_cpu_reanalyses/runs/20261220_main/analysis/A11/reversals_and_flips.csv")); c = list(a11[0]); w2 = {(r["model"] if "model" in r else r[c[0]], r["parser"]): r for r in a11 if "gridbase->wrap60" in r.values() and "reversal_among_jointly_accepted" in r.values()}
for (m, ps), r in w2.items():
    if m in O.keys() | {"Gemma-4-12B"}: m2 = m.replace("Gemma-4", "Gemma4"); q = out[m2, "last-verdict" if ps == "lenient" else "single-line", "80 vs 60 columns", "all pairs", "pooled", "outcome changed"]; v = list(r.values()); k = v.index("reversal_among_jointly_accepted"); same = [v[k + 1], v[k + 2]] == [q["reversed"], q["accepted_in_both"]]; bad += not same; print("A11 80 vs 60", m2, ps, v[k + 1], "/", v[k + 2], "equal" if same else "DIFFERENT")
print("E23_CHECK_OK" if not bad else "E23_CHECK_FAIL"); sys.exit(bool(bad))
