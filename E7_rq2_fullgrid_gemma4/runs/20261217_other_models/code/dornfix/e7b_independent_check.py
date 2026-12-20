#!/usr/bin/env python3
"""Independent recomputation for e7b_analyze.py and the flip tables (shares no code with either).
Point estimates are recomputed with plain loops over the raw JSONL; bootstrap intervals are recomputed for a
random sample of rows with a separately written cluster-weight routine. Prints E7B_CHECK_OK.
dornfix copy (2026-12-19): usage LABEL_DIR=<dir> e7b_independent_check.py --analysis DIR --models ...; gold and the
pair set come from $LABEL_DIR/rq2_pairs_3000_seed42.csv (other pairs are skipped); flips are read from DIR/flips_lenient."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import argparse
import csv
import itertools
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = Path(_REPRO_ROOT + "/E7_rq2_fullgrid_gemma4/runs")
RUN = RUNS / "20261217_other_models"
PKG = Path(_REPRO_ROOT + "/original_archive")
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B",
         "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
BASE = "monokai_dark__fs20__wrap80__lnon"
LANGS = ("java", "python", "cuda")
TOL = 1e-9
LABELS = Path(os.environ["LABEL_DIR"]) / "rq2_pairs_3000_seed42.csv"   # dornfix: no default


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def gold():
    return {r["protocol_pair_id"]: r["human_preference"] for r in read_csv(LABELS)}


def n_label():
    n = defaultdict(int)
    for r in read_csv(LABELS):
        n[r["language"]] += 1
    return n


def clusters():
    groups, out = {}, {}
    for r in read_csv(PKG / "data/snippets/snippets_552_with_human_ratings.csv"):
        key = r["language"] + "\x00" + re.sub(r"\s+", " ", r["raw_code"]).strip()
        out[r["rq0_id"]] = key
    ids = {k: i for i, k in enumerate(sorted(set(out.values())))}
    return {s: ids[k] for s, k in out.items()}


def load(key):
    calls = {}
    raw = RUNS / "20261219_qwen3_24gb/raw" if key == "qwen3" else RUN / f"raw_{key}"   # protocol Addendum 3
    for f in sorted(raw.glob(f"{key}__c*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            k = (r["condition"], r["pair_id"], r["order"])
            assert k not in calls
            calls[k] = {x: r[x] for x in ("language", "snippet_first", "snippet_second", "strict_choice",
                                          "lenient_choice", "effective_margin")}
    assert len(calls) == 102000
    return calls


def pair_values(calls, parser, g):
    """(condition, language) -> {pair_id: dict}"""
    out = defaultdict(dict)
    for (cnd, pid, order), r in calls.items():
        if order != "AB" or pid not in g:   # dornfix: pairs outside the label file are not analysed
            continue
        s = calls[(cnd, pid, "BA")]
        i, j = r["snippet_first"], r["snippet_second"]
        assert s["snippet_first"] == j and s["snippet_second"] == i
        ca, cb = r[f"{parser}_choice"], s[f"{parser}_choice"]
        pick_ab = {"A": i, "B": j}.get(ca); pick_ba = {"A": j, "B": i}.get(cb)
        both = pick_ab is not None and pick_ba is not None
        accepted = both and pick_ab == pick_ba
        ma, mb = r["effective_margin"], s["effective_margin"]
        c = 0.0 if ma is None or mb is None else (ma - mb) / 2
        want = 1 if g[pid] == i else -1
        dval = 0.5 if c == 0 else float((1 if c > 0 else -1) == want)
        out[(cnd, r["language"])][pid] = dict(
            i=i, j=j, both=both, accepted=accepted, correct=accepted and pick_ab == g[pid],
            AA=both and ca == "A" and cb == "A", BB=both and ca == "B" and cb == "B", d=dval, tie=(c == 0),
            invalid=(pick_ab is None) + (pick_ba is None), pick_ab=pick_ab, pick_ba=pick_ba)
    return out


def weights(pids, vals, clus, seed=20261216, reps=10000):
    """Separately written version of the snippet-cluster pair weights."""
    ci = [clus[vals[p]["i"]] for p in pids]; cj = [clus[vals[p]["j"]] for p in pids]
    uniq = sorted(set(ci) | set(cj)); pos = {c: n for n, c in enumerate(uniq)}
    draws = np.random.default_rng(seed).multinomial(len(uniq), [1.0 / len(uniq)] * len(uniq), size=reps).astype(float)
    a = np.array([pos[c] for c in ci]); b = np.array([pos[c] for c in cj])
    w = draws[:, a] * draws[:, b]
    for n in range(len(pids)):
        if a[n] == b[n]:
            w[:, n] = draws[:, a[n]]
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--analysis", type=Path, required=True)   # dornfix
    args = ap.parse_args()
    g, clus = gold(), clusters(); nl = n_label()
    out = args.analysis
    met = read_csv(out / "condition_metrics.csv")
    delta = read_csv(out / "delta_vs_baseline.csv")
    flips = read_csv(out / "flips_lenient/flips_by_group.csv")
    checked, worst = 0, 0.0
    rng = random.Random(7)

    def cmp(a, b, what):
        nonlocal checked, worst
        dev = abs(float(a) - float(b)); worst = max(worst, dev); checked += 1
        assert dev < 1e-6, (what, a, b)

    for key in args.models:
        name = NAMES[key]; calls = load(key)
        for parser in ("strict", "lenient"):
            pv = pair_values(calls, parser, g)
            point = {}
            for (cnd, lang), v in pv.items():
                n = len(v); assert n == nl[lang]
                acc = sum(x["accepted"] for x in v.values()); cor = sum(x["correct"] for x in v.values())
                point[(cnd, lang)] = dict(S=1 - acc / n, E=cor / n, D=sum(x["d"] for x in v.values()) / n,
                                          cond_acc=cor / acc if acc else float("nan"))
                row = [r for r in met if r["model"] == name and r["parser"] == parser and r["condition"] == cnd and r["language"] == lang]
                assert len(row) == 1; row = row[0]
                for k, val in (("n_accepted", acc), ("n_correct", cor), ("n_AA", sum(x["AA"] for x in v.values())),
                               ("n_BB", sum(x["BB"] for x in v.values())), ("n_D_ties", sum(x["tie"] for x in v.values())),
                               ("invalid_calls", sum(x["invalid"] for x in v.values()))):
                    cmp(row[k], val, (name, parser, cnd, lang, k))
                for k, val in point[(cnd, lang)].items():
                    cmp(row[k], val, (name, parser, cnd, lang, k))
            conds = sorted({c for c, _ in point})
            for cnd in conds:
                row = [r for r in met if r["model"] == name and r["parser"] == parser and r["condition"] == cnd and r["language"] == "equal_weight_mean"][0]
                for k in ("S", "E", "D", "cond_acc"):
                    cmp(row[k], sum(point[(cnd, l)][k] for l in LANGS) / 3, (name, parser, cnd, "mean", k))
            for r in delta:
                if r["model"] != name or r["parser"] != parser:
                    continue
                k, l, cnd = r["metric"], r["language"], r["condition"]
                if l == "equal_weight_mean":
                    want = sum(point[(cnd, x)][k] - point[(BASE, x)][k] for x in LANGS) / 3
                else:
                    want = point[(cnd, l)][k] - point[(BASE, l)][k]
                cmp(float(r["delta_pp"]) / 100, want, (name, parser, l, k, cnd))
            # bootstrap intervals for a random sample of (condition, language, metric)
            for _ in range(6):
                cnd = rng.choice(conds); lang = rng.choice(LANGS); k = rng.choice(["S", "E", "D", "cond_acc"])
                v = pv[(cnd, lang)]; pids = sorted(v)
                vb = pv[(BASE, lang)]
                w = weights(pids, vb, clus)
                num = {"S": [not v[p]["accepted"] for p in pids], "E": [v[p]["correct"] for p in pids],
                       "D": [v[p]["d"] for p in pids], "cond_acc": [v[p]["correct"] for p in pids]}[k]
                den = [v[p]["accepted"] for p in pids] if k == "cond_acc" else [1.0] * len(pids)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bt = (w @ np.array(num, float)) / (w @ np.array(den, float))
                lo, hi = np.nanpercentile(bt, [2.5, 97.5])
                row = [r for r in met if r["model"] == name and r["parser"] == parser and r["condition"] == cnd and r["language"] == lang][0]
                cmp(row[k + "_lo"], lo, (name, cnd, lang, k, "lo")); cmp(row[k + "_hi"], hi, (name, cnd, lang, k, "hi"))
            # flips (lenient file only): fixed-order flip rate of the theme group and of each perturbation
            if parser == "lenient":
                themes, fonts, wraps = ("monokai_dark", "friendly_light", "mono_light"), (20, 24), (80, 60)
                cond = lambda t, f, w: f"{t}__fs{f}__wrap{w}__lnon"  # noqa: E731
                groups = {"theme": [(cond(a, f, w), cond(b, f, w)) for f in fonts for w in wraps for a, b in itertools.combinations(themes, 2)],
                          "no_indent": [(BASE, "no_indent")], "gaussian_sigma_4": [(BASE, "gaussian_sigma_4")]}
                for grp, cs in groups.items():
                    for lang in LANGS:
                        num = den = 0
                        for a, b in cs:
                            for p in pv[(a, lang)]:
                                for o in ("pick_ab", "pick_ba"):
                                    x, y = pv[(a, lang)][p][o], pv[(b, lang)][p][o]
                                    if x is not None and y is not None:
                                        den += 1; num += x != y
                        row = [r for r in flips if r["model"] == name and r["group"] == grp and r["language"] == lang and r["measure"] == "fixed_order_flip"][0]
                        cmp(float(row["value_pct"]) / 100, num / den, (name, grp, lang, "flip"))
                        cmp(row["denominator"], den, (name, grp, lang, "flip_den"))
    # replication: Qwen2.5 vs archived full grid, same chosen snippet (lenient)
    rep = read_csv(out / "replication_checks.csv")
    if "qwen" in args.models:
        calls = load("qwen"); pv = pair_values(calls, "lenient", g)
        arch = {}
        for r in read_csv(PKG / "results/rq2_reliability/full_grid_2models/A_B_PAIR_LEVEL.csv"):
            if r["model"] != "Qwen/Qwen2.5-VL-7B-Instruct" or (r["experiment"] == "perturbation" and r["condition"] == "baseline"):
                continue
            arch[(r["condition"], r["pair_id"])] = (r["selected_ab"] or None, r["selected_ba"] or None)
        for (cnd, lang), v in pv.items():
            same = sum((v[p]["pick_ab"] == arch[(cnd, p)][0]) + (v[p]["pick_ba"] == arch[(cnd, p)][1]) for p in v)
            row = [r for r in rep if r["model"] == NAMES["qwen"] and r["parser_new"] == "lenient" and r["condition"] == cnd and r["language"] == lang]
            assert len(row) == 1
            cmp(row[0]["same_chosen_snippet"], same, ("rep", cnd, lang))
    print(f"compared {checked} numbers; max abs deviation {worst:.3g}")
    print("E7B_CHECK_OK")


if __name__ == "__main__":
    main()
