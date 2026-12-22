#!/usr/bin/env python3
"""Pair outcomes of three API models and five open judges on the same 883 pairs. Definitions: ../protocol.md. Prints E23_OK."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", "All-NaN slice")   # four rows have no value: one language has no pair accepted in both conditions
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; sys.path.insert(0, str(EXP / "E2_E6/common")); import stats as S
LANGS = ["java", "python", "cuda"]; E13 = EXP / "E13_frontier_api/runs/20261219_api3"; E7 = EXP / "E7_rq2_fullgrid_gemma4/runs"
E15 = next(p for p in (EXP / "E15_supplement", EXP / "E15_r12_supplement") if p.is_dir()) / "runs/20261221_main/raw"
API = {"opus55": "Claude Opus 5.5", "haiku55": "Claude Haiku 5.5", "sol62": "GPT-6.2 Sol"}
OPEN = {"qwen": "Qwen2.5-VL-7B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B"}
PARSERS = {"last-verdict": "lenient", "single-line": "strict"}


def read(p): return [json.loads(l) for l in open(p)]


calls = [json.loads(l)["meta"] for l in open(E13 / "calls/e13_calls.jsonl")]
P = pd.DataFrame([dict(pair=m["pair"], language=m["language"], i=m["first"], j=m["second"]) for m in calls if m["condition"] == "base" and m["order"] == "AB"])
P = pd.concat([P[P.language == l].sort_values("pair") for l in LANGS]).reset_index(drop=True); assert len(P) == 883
where = {}
for q in P.itertuples(): where[q.i, q.j] = (q.pair, 0); where[q.j, q.i] = (q.pair, 1)
cl = S.snippet_clusters(); IX = [(P.language == l).to_numpy() for l in LANGS]
W = [S.pair_weights(cl[P.i[j]].to_numpy(), cl[P.j[j]].to_numpy(), np.random.default_rng(S.SEED)) for j in IX]


def outcome(presented):
    """presented: iterable of (first snippet, second snippet, chosen snippet or None) -> 883 outcomes, '' = deferred"""
    c = {}
    for a, b, s in presented:
        k = where.get((a, b))
        if k is None: continue
        assert k not in c and s in (a, b, None); c[k] = s
    assert len(c) == 1766
    return np.array([c[p, 0] if c[p, 0] is not None and c[p, 0] == c[p, 1] else "" for p in P.pair], object)


def letter(r, field, first="A"): v = r.get(field); return None if v not in ("A", "B") else r["snippet_first"] if v == first else r["snippet_second"]


def interval(num, den, keep):
    """pooled and equal-language ratio of num to den over the kept pairs, each with its percentile interval in %"""
    parts = [(w[:, keep[j]] @ num[j & keep], w[:, keep[j]] @ den[j & keep], num[j & keep].sum(), den[j & keep].sum()) for w, j in zip(W, IX) if (j & keep).any()]
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = 100 * sum(x[2] for x in parts) / sum(x[3] for x in parts), 100 * sum(x[0] for x in parts) / sum(x[1] for x in parts)
        mean = 100 * np.mean([x[2] / x[3] for x in parts]), 100 * np.mean([x[0] / x[1] for x in parts], axis=0)
    return {k: (e, *S.ci(b)) for k, (e, b) in (("pooled", pooled), ("language_mean", mean))}


rows = []
def compare(model, kind, name, runs, parser, a, b, subset="all pairs", keep=None, ref=None):
    keep = np.ones(883, bool) if keep is None else keep; one = np.ones(883); x, y = a != "", b != ""; ch = a != b; both = x & y
    n = dict(changed=ch, reversed=ch & both, accepted_in_both=both, entered_deferral=x & ~y, left_deferral=~x & y); assert (n["changed"] == (n["reversed"] | n["entered_deferral"] | n["left_deferral"])).all()
    todo = [("outcome changed", ch, one), ("reversed among accepted in both", ch & both, both)]
    if ref is not None: todo.append(("excess over repeat", ch.astype(float) - ref, one))
    for scope, k in [("", keep), *((l, keep & j) for l, j in zip(LANGS, IX))]:
        for what, u, d in todo:
            for s, (e, lo, hi) in interval(u.astype(float), d.astype(float), k).items():
                if scope and s == "language_mean": continue
                rows.append(dict(model=model, kind=kind, comparison=name, parser=parser, pairs=subset, scope=scope or s, measure=what, numerator=int(u[k].sum()), denominator=int(d[k].sum()), estimate=e, ci_low=lo, ci_high=hi,
                                 **{c: int(v[k].sum()) for c, v in n.items()}, runs=runs))
    return ch.astype(float)


for m, name in API.items():
    R = read(E13 / f"raw/{m}.jsonl"); refused = {r["pair"] for r in R if r["refusal"]}; ok = ~P.pair.isin(refused).to_numpy(); print(name, "pairs with a refusal:", len(refused))
    for ps, f in PARSERS.items():
        o = {c: outcome((r["first"], r["second"], r[f + "_snippet"]) for r in R if r["condition"] == c) for c in ("source", "base", "repeat", "wrap60", "blur4", "labelswap")}
        for sub, keep in [("all pairs", None)] + ([("without pairs with a refusal", ok)] if refused else []):
            ref = compare(name, "API", "base vs repeat", "E13", ps, o["base"], o["repeat"], sub, keep)
            for x, y in (("source", "base"), ("base", "wrap60"), ("base", "blur4"), ("base", "labelswap")): compare(name, "API", f"{x} vs {y}", "E13", ps, o[x], o[y], sub, keep, ref)
for m, name in OPEN.items():
    e1 = {a: read(EXP / f"E1_text_vs_image/results/raw/{m}/{a}_AB.jsonl") + read(EXP / f"E1_text_vs_image/results/raw/{m}/{a}_BA.jsonl") for a in ("text", "image")}
    for r in e1["text"] + e1["image"]: r["s"] = {"FINAL_VERDICT: A": "A", "FINAL_VERDICT: B": "B"}.get(r["raw_output"].strip())   # E1 stores only the last-verdict letter
    g = E7 / ("20261219_qwen3_24gb/raw" if m == "qwen3" else f"20261217_other_models/raw_{m}"); grid = {w: read(g / f"{m}__{c}__monokai_dark__fs20__wrap{w}__lnon.jsonl") for w, c in ((80, "c07"), (60, "c08"))}
    e2 = [r for r in read(EXP / f"E2_E6/E2/runs/20261217_p0_unchanged/raw/{m}__e2_calls.jsonl") if r["route"] == "image" and r["first_label"] == "A"]
    a = read(E15 / f"{m}__g1_rep_p0w80_s20261222.jsonl"); b = [r for r in read(E15 / f"{m}__g1_main.jsonl") if r["prompt"] == "P0" and r["width"] == 80] if m in ("qwen", "gemma4") else read(E15 / f"{m}__g1_rep_p0w80_s20261223.jsonl")
    for ps, f in PARSERS.items():
        o = lambda R, f=f + "_choice": outcome((r["snippet_first"], r["snippet_second"], letter(r, f)) for r in R)
        t = {k: outcome((r["snippet_first"], r["snippet_second"], letter(r, "s" if ps == "single-line" else "parsed_choice")) for r in v) for k, v in e1.items()}
        rep = compare(name, "open", "identical request repeated", "E15 G1, same 24 GB slices", ps, o(b), o(a))
        base = o(grid[80]); compare(name, "open", "text vs image", "E1 matched environment, 48 GB", ps, t["text"], t["image"])
        compare(name, "open", "80 vs 60 columns", "E7 grid, 24 GB" if m == "qwen3" else "E7 grid, 48 GB", ps, base, o(grid[60]), ref=rep)
        compare(name, "open", "identical request, two earlier runs", "E2 P0 vs E7 grid", ps, outcome((r["first"], r["second"], None if r[f + "_choice"] not in ("A", "B") else r["first"] if r[f + "_choice"] == "A" else r["second"]) for r in e2), base)
d = pd.DataFrame(rows); d.to_csv(RUN / "analysis/pair_outcomes_api_and_open.csv", index=False, float_format="%.4f", lineterminator="\n")
v = d[(d.measure == "outcome changed") & (d.scope == "pooled")]; print(v[["model", "comparison", "parser", "pairs", "changed", "reversed", "accepted_in_both", "entered_deferral", "left_deferral", "denominator"]].to_string(index=False)); print("E23_OK", len(d))
