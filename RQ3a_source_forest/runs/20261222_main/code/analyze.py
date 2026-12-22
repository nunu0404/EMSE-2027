#!/usr/bin/env python3
"""Accuracy of the source forest and of the image judges at equal coverage, with bootstrap intervals (see ../README.md).
Usage: python3 -B code/analyze.py            reads analysis/pair_predictions.csv, writes the tables next to it"""
import os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import forest as F
OUT = F.RUN / "analysis"; Q = (0.25, 0.50, 0.75, 1.00); LANGS = F.LANGS; CHUNK = 250
JUDGES = {"qwen": "Qwen2.5-VL-7B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B"}
NAME = {"forest": "Source forest", **JUDGES}


def judge_rows(pairs):
    """archived image runs: averaged margin c (confidence |c|, choice by sign; zero or missing = error) and the order check"""
    files = ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv")
    d = pd.concat([pd.read_csv(F.EXP / "original_archive/results/rq1_viability/pair_level" / n) for n in files])
    d["c"] = d.content_margin.where(d.content_margin.notna(), d.content_margin_c)
    prefers_i = pairs.human_preference.eq(pairs.snippet_i).to_numpy(); right = lambda v: np.where(v > 0, prefers_i, np.where(v < 0, ~prefers_i, False)).astype(float); out = {}
    for k in JUDGES:
        e = d[d.model_key == k].set_index("pair_id").loc[pairs.protocol_pair_id]; c = e.c.to_numpy(float)
        out[k] = dict(conf=np.where(np.isnan(c), -1.0, np.abs(c)), correct=right(c), accepted=e.valid.astype(bool).to_numpy(), order_correct=right(e.model_sign.to_numpy(float)))
    return out


def ranked(conf):  # pairs are stored in pair-id order, so a stable sort breaks ties by identifier
    return np.argsort(-conf, kind="stable")


def accuracy(correct, order, weight, amounts):
    """weight: replicates x pairs; amounts: replicates x k.  Weighted accuracy of the first `amount` of weight in ranking order,
    with fractional weight for the pair at the cutoff."""
    w = weight[:, order]; y = correct[order]; cum = np.cumsum(w, axis=1); hit = np.cumsum(w * y, axis=1); r = np.arange(len(w))[:, None]
    k = np.stack([np.searchsorted(cum[i], amounts[i] - 1e-9) for i in r[:, 0]]).clip(max=w.shape[1] - 1)
    return (hit[r, k] - (cum[r, k] - amounts) * y[k]) / amounts


def draws(ends, reps, seed):
    """group counts per replicate and the position of both endpoint groups; groups are numbered in sorted source order"""
    g, inv = np.unique(ends, return_inverse=True); inv = inv.reshape(ends.shape); assert (ends[0] != ends[1]).all()
    return np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), size=reps).astype(float), inv


def task(a):
    """one system in one language -> {name: (point, replicates)}; coverage in Q or matched to the accepted weight of a judge"""
    ends, conf, correct, reps, seed, quantiles, accepted = a; n = len(conf); o = ranked(conf); c, inv = draws(ends, reps, seed)
    amounts = lambda w: np.column_stack([q * w.sum(1) for q in quantiles] + [w[:, v].sum(1) for v in accepted])
    point = accuracy(correct, o, np.ones((1, n)), amounts(np.ones((1, n))))[0]
    boot = np.vstack([accuracy(correct, o, w, amounts(w)) for w in (c[s:s + CHUNK][:, inv[0]] * c[s:s + CHUNK][:, inv[1]] for s in range(0, reps, CHUNK))])
    return point, boot


def ci(v): return [100 * x for x in np.percentile(v, [2.5, 97.5])]


def evaluate(p, reps=2000, seed=20261216):
    """p: pair predictions of one forest.  Returns the four result tables."""
    pairs = F.pair_table(); assert (p.protocol_pair_id.to_numpy() == pairs.protocol_pair_id.to_numpy()).all()
    s = F.snippets(); key = s.language + "\x00" + s.raw_code.map(lambda c: re.sub(r"\s+", " ", c).strip()); group = pd.Series(key.groupby(key).ngroup(), index=s.index)
    ends = np.stack([group.loc[pairs.snippet_i], group.loc[pairs.snippet_j]]); J = judge_rows(pairs); lang = pairs.language.to_numpy()
    S = {"forest": dict(conf=(p.forest_score_i - p.forest_score_j).abs().to_numpy(), correct=p.forest_correct.to_numpy(float)), **J}
    same = s.dataset_name.loc[pairs.snippet_i].to_numpy() == s.dataset_name.loc[pairs.snippet_j].to_numpy()
    full = {l: np.flatnonzero(lang == l) for l in LANGS}; within = {l: np.flatnonzero((lang == l) & (same | (l != "java"))) for l in LANGS}
    todo = {("main", k, l): (ends[:, i], v["conf"][i], v["correct"][i], reps, seed, Q, [J[m]["accepted"][i] for m in J] if k == "forest" else [v["accepted"][i]]) for k, v in S.items() for l, i in full.items()}
    todo |= {("within", k, l): (ends[:, i], v["conf"][i], v["correct"][i], 10000, 20261220, (0.5,), []) for k, v in S.items() for l, i in within.items()}
    with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as ex: R = dict(zip(todo, ex.map(task, todo.values())))
    for part in ("main", "within"):  # language means over the columns that every system has
        for k in S: R[part, k, "mean"] = tuple(np.mean([R[part, k, l][x] for l in LANGS], axis=0) for x in (0, 1))
    npairs = {l: len(i) for l, i in full.items()} | {"mean": len(pairs)}

    def minus(part, k, l, col, col_forest):
        (a, x), (b, y) = R[part, k, l], R[part, "forest", l]; lo, hi = ci(x[:, col] - y[:, col_forest]); return dict(difference_pp=100 * (a[col] - b[col_forest]), ci_low=lo, ci_high=hi)
    A = []
    for k in S:
        for c, q in enumerate(Q):
            for l in (*LANGS, "mean"): lo, hi = ci(R["main", k, l][1][:, c]); A.append(dict(system=NAME[k], language=l, coverage_pct=int(100 * q), pairs=npairs[l], accuracy_pct=100 * R["main", k, l][0][c], ci_low=lo, ci_high=hi))
    A = pd.DataFrame(A)
    D = pd.DataFrame([dict(judge=NAME[k], language=l, coverage_pct=int(100 * q), **minus("main", k, l, c, c)) for k in J for c, q in enumerate(Q) for l in ("mean", *LANGS)])
    M = []
    for m, (k, v) in enumerate(J.items()):
        n = {l: int(v["accepted"][i].sum()) for l, i in full.items()}; x = minus("main", k, "mean", 4, 4 + m); lo, hi = ci(R["main", "forest", "mean"][1][:, 4 + m])
        both = sum(int(v["accepted"][i][ranked(v["conf"][i])[:n[l]]].sum()) for l, i in full.items())
        M.append(dict(judge=NAME[k], decided=sum(n.values()), **{l + "_decided": n[l] for l in LANGS}, order_check_accuracy_pct=100 * np.mean([v["order_correct"][i][v["accepted"][i]].mean() for i in full.values()]),
                      largest_margins_accuracy_pct=100 * R["main", k, "mean"][0][4], forest_accuracy_pct=100 * R["main", "forest", "mean"][0][4 + m], forest_ci_low=lo, forest_ci_high=hi, **{f"forest_{l}_pct": 100 * R["main", "forest", l][0][4 + m] for l in LANGS},
                      selected_by_both_image_rules=both, margins_minus_forest_pp=x["difference_pp"], margins_minus_forest_ci_low=x["ci_low"], margins_minus_forest_ci_high=x["ci_high"]))
    M = pd.DataFrame(M)
    W = pd.DataFrame([dict(judge=NAME[k], pairs=sum(map(len, within.values())), java_pairs=len(within["java"]), coverage_pct=50, judge_accuracy_pct=100 * R["within", k, "mean"][0][0], forest_accuracy_pct=100 * R["within", "forest", "mean"][0][0], **minus("within", k, "mean", 0, 0)) for k in J])
    return dict(accuracy_at_coverage=A, judge_minus_forest=D, accuracy_at_judge_decisions=M, within_dataset_half_coverage=W)


def main():
    T = evaluate(pd.read_csv(OUT / "pair_predictions.csv", keep_default_na=False)); A, D, M, W = T.values()
    for n, d in T.items(): d.to_csv(OUT / f"{n}.csv", index=False)
    pd.set_option("display.width", 250); f = A[A.system.eq("Source forest")]
    print(f.pivot(index="language", columns="coverage_pct", values="accuracy_pct").round(3).to_string()); print(A[A.language.eq("mean")].pivot(index="system", columns="coverage_pct", values="accuracy_pct").round(2).to_string())
    print(D[D.language.eq("mean")].round(2).to_string(index=False)); print(M.round(2).T.to_string()); print(W.round(2).to_string(index=False)); print("FOREST_ANALYSIS_OK")


if __name__ == "__main__": main()
