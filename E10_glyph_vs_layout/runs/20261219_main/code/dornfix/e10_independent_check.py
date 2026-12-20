#!/usr/bin/env python3
"""Independent recomputation for e10_analyze.py (shares no code with it).
Point values, counts, contrasts, values against chance, flips and replication counts are recomputed with plain
loops over the raw JSONL; bootstrap intervals are recomputed for a random sample of rows with a separately written
cluster-weight routine; Holm-adjusted p values are recomputed from the reported bootstrap p values.
usage: e10_independent_check.py [--raw DIR] [--analysis DIR] [--no-replication]      Prints E10_CHECK_OK.
dornfix copy (2026-12-19): usage LABEL_DIR=<dir> e10_independent_check.py ...; gold and the pair set come from
$LABEL_DIR/rq2_pairs_3000_seed42.csv (other pairs are skipped)."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import argparse
import csv
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[2]   # dornfix: copy lives in code/dornfix/
LABELS = Path(os.environ["LABEL_DIR"]) / "rq2_pairs_3000_seed42.csv"   # dornfix: no default
PKG = Path(_REPRO_ROOT + "/original_archive")
E7 = Path(_REPRO_ROOT + "/E7_rq2_fullgrid_gemma4/runs")
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B"}
SCREENS = ("original", "mask", "shuffle")
LANGS = ("java", "python", "cuda")
MEAN = "equal_weight_mean"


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
    key = {}
    for r in read_csv(PKG / "data/snippets/snippets_552_with_human_ratings.csv"):
        key[r["rq0_id"]] = r["language"] + "\x00" + re.sub(r"\s+", " ", r["raw_code"]).strip()
    ids = {k: n for n, k in enumerate(sorted(set(key.values())))}
    return {s: ids[k] for s, k in key.items()}


def load(raw, key):
    calls = {}
    for n, s in enumerate(SCREENS):
        for line in open(raw / f"{key}__c{n}_{s}.jsonl"):
            r = json.loads(line)
            k = (r["condition"], r["pair_id"], r["order"])
            assert k not in calls and r["condition"] == s
            calls[k] = r
    assert len(calls) == 18000
    return calls


def pairs(calls, parser, g):
    out = defaultdict(dict)  # (screen, language) -> pair id -> values
    for (scr, pid, order), r in calls.items():
        if order != "AB" or pid not in g:   # dornfix: pairs outside the label file are not analysed
            continue
        s = calls[(scr, pid, "BA")]
        i, j = r["snippet_first"], r["snippet_second"]
        assert s["snippet_first"] == j and s["snippet_second"] == i
        pa = {"A": i, "B": j}.get(r[parser + "_choice"]); pb = {"A": j, "B": i}.get(s[parser + "_choice"])
        both = pa is not None and pb is not None
        acc = both and pa == pb
        ma, mb = r["effective_margin"], s["effective_margin"]
        c = 0.0 if ma is None or mb is None else (ma - mb) / 2
        sign = 0 if c == 0 else (1 if c > 0 else -1)
        out[(scr, r["language"])][pid] = dict(
            i=i, j=j, pa=pa, pb=pb, both=both, acc=acc, cor=acc and pa == g[pid],
            AA=both and pa == i and pb == j, BB=both and pa == j and pb == i,
            d=0.5 if sign == 0 else float(sign == (1 if g[pid] == i else -1)), tie=c == 0,
            inv=(pa is None) + (pb is None), first=(pa == i) + (pb == j))
    return out


def draw_weights(ids, v, clus, reps=10000, seed=20261216):
    a_c = [clus[v[p]["i"]] for p in ids]; b_c = [clus[v[p]["j"]] for p in ids]
    groups = sorted(set(a_c) | set(b_c)); where = {c: n for n, c in enumerate(groups)}
    counts = np.random.default_rng(seed).multinomial(len(groups), [1.0 / len(groups)] * len(groups), size=reps).astype(float)
    a = np.array([where[c] for c in a_c]); b = np.array([where[c] for c in b_c])
    w = counts[:, a] * counts[:, b]
    for n in range(len(ids)):
        if a[n] == b[n]:
            w[:, n] = counts[:, a[n]]
    return w


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k]); out, run = {}, 0.0
    for n, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - n) * ps[k])); out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RUN / "raw"); ap.add_argument("--analysis", type=Path, default=RUN / "analysis")
    ap.add_argument("--no-replication", action="store_true")
    args = ap.parse_args()
    g, clus = gold(), clusters(); nl = n_label()
    met = read_csv(args.analysis / "screen_metrics.csv"); con = read_csv(args.analysis / "contrasts.csv")
    cha = read_csv(args.analysis / "against_chance.csv"); fl = read_csv(args.analysis / "flips.csv")
    n_checked, worst = 0, 0.0
    rng = random.Random(11)

    def cmp(a, b, what):
        nonlocal n_checked, worst
        a, b = float(a), float(b)
        if math.isnan(a) and math.isnan(b):
            n_checked += 1; return
        dev = abs(a - b); worst = max(worst, dev); n_checked += 1
        assert dev < 1e-6, (what, a, b)

    def one(rows, **kw):
        x = [r for r in rows if all(r[k] == v for k, v in kw.items())]
        assert len(x) == 1, kw
        return x[0]

    for key, name in NAMES.items():
        calls = load(args.raw, key)
        for parser in ("strict", "lenient"):
            pv = pairs(calls, parser, g)
            pt = {}
            for (scr, lang), v in pv.items():
                n = len(v); assert n == nl[lang]
                acc = sum(x["acc"] for x in v.values()); cor = sum(x["cor"] for x in v.values())
                pt[(scr, lang)] = dict(S=1 - acc / n, E=cor / n, D=sum(x["d"] for x in v.values()) / n,
                                       cond_acc=cor / acc if acc else float("nan"))
                row = one(met, model=name, parser=parser, screen=scr, language=lang)
                for k, val in (("n_accepted", acc), ("n_correct", cor), ("n_AA", sum(x["AA"] for x in v.values())),
                               ("n_BB", sum(x["BB"] for x in v.values())), ("n_D_ties", sum(x["tie"] for x in v.values())),
                               ("invalid_calls", sum(x["inv"] for x in v.values())),
                               ("first_position_rate", sum(x["first"] for x in v.values()) / (2 * n))):
                    cmp(row[k], val, (name, parser, scr, lang, k))
                for k, val in pt[(scr, lang)].items():
                    cmp(row[k], val, (name, parser, scr, lang, k))
            for scr in SCREENS:
                pt[(scr, MEAN)] = {k: sum(pt[(scr, l)][k] for l in LANGS) / 3 for k in ("S", "E", "D", "cond_acc")}
                row = one(met, model=name, parser=parser, screen=scr, language=MEAN)
                for k, val in pt[(scr, MEAN)].items():
                    cmp(row[k], val, (name, parser, scr, "mean", k))
            # contrasts and their Holm families
            fam = defaultdict(dict)
            for r in con:
                if r["model"] != name or r["parser"] != parser:
                    continue
                a, b = r["contrast"].split(" - ")
                cmp(float(r["delta_pp"]) / 100, pt[(a, r["language"])][r["metric"]] - pt[(b, r["language"])][r["metric"]],
                    (name, parser, r["language"], r["metric"], r["contrast"]))
                fam[(r["language"], r["metric"])][r["contrast"]] = (float(r["bootstrap_p"]), float(r["holm_p"]))
            assert len(fam) == 4 * 3 and all(len(x) == 3 for x in fam.values())
            for x in fam.values():
                h = holm({k: p for k, (p, _) in x.items()})
                for k, (_, hp) in x.items():
                    cmp(hp, h[k], (name, parser, "holm", k))
            # against chance
            fam = defaultdict(dict)
            for r in cha:
                if r["model"] != name or r["parser"] != parser:
                    continue
                cmp(r["value"], pt[(r["screen"], r["language"])][r["metric"]], (name, parser, "chance", r["screen"], r["metric"]))
                fam[r["language"]][(r["screen"], r["metric"])] = (float(r["bootstrap_p"]), float(r["holm_p"]))
            assert len(fam) == 4 and all(len(x) == 6 for x in fam.values())
            for x in fam.values():
                h = holm({k: p for k, (p, _) in x.items()})
                for k, (_, hp) in x.items():
                    cmp(hp, h[k], (name, parser, "chance holm", k))
            # flips
            fmean = defaultdict(list)
            for a, b in (("original", "mask"), ("original", "shuffle"), ("mask", "shuffle")):
                for lang in LANGS:
                    va, vb = pv[(a, lang)], pv[(b, lang)]
                    fn = fd = cn = cd = tn = 0
                    for p in va:
                        for o in ("pa", "pb"):
                            if va[p][o] is not None and vb[p][o] is not None:
                                fd += 1; fn += va[p][o] != vb[p][o]
                        if va[p]["acc"] and vb[p]["acc"]:
                            cd += 1; cn += va[p]["pa"] != vb[p]["pa"]
                        tn += va[p]["acc"] != vb[p]["acc"]
                    for meas, num, den in (("fixed_order_flip", fn, fd), ("accepted_in_both_but_different_snippet", cn, cd),
                                           ("accepted_under_exactly_one", tn, len(va))):
                        row = one(fl, model=name, parser=parser, language=lang, screens=f"{a} vs {b}", measure=meas)
                        val = num / den if den else float("nan")
                        cmp(float(row["value_pct"]) / 100, val, (name, parser, a, b, lang, meas))
                        cmp(row["numerator"], num, (name, a, b, lang, meas, "num")); cmp(row["denominator"], den, (name, a, b, lang, meas, "den"))
                        fmean[(a, b, meas)].append(val)
            for (a, b, meas), vals in fmean.items():
                row = one(fl, model=name, parser=parser, language=MEAN, screens=f"{a} vs {b}", measure=meas)
                cmp(float(row["value_pct"]) / 100, sum(vals) / 3, (name, parser, a, b, "mean", meas))
            # bootstrap intervals for a random sample of screen x language x metric
            for _ in range(8):
                scr = rng.choice(SCREENS); lang = rng.choice(LANGS); k = rng.choice(["S", "E", "D", "cond_acc"])
                v = pv[(scr, lang)]; ids = sorted(v)
                w = draw_weights(ids, pv[("original", lang)], clus)
                num = {"S": [not v[p]["acc"] for p in ids], "E": [v[p]["cor"] for p in ids], "D": [v[p]["d"] for p in ids],
                       "cond_acc": [v[p]["cor"] for p in ids]}[k]
                den = [v[p]["acc"] for p in ids] if k == "cond_acc" else [1.0] * len(ids)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bt = (w @ np.array(num, float)) / (w @ np.array(den, float))
                lo, hi = np.nanpercentile(bt, [2.5, 97.5])
                row = one(met, model=name, parser=parser, screen=scr, language=lang)
                cmp(row[k + "_lo"], lo, (name, parser, scr, lang, k, "lo")); cmp(row[k + "_hi"], hi, (name, parser, scr, lang, k, "hi"))
        if not args.no_replication:
            rep = read_csv(args.analysis / "replication_original_vs_e7.csv")
            refs = {"qwen": {"E7 Qwen2.5 run, 2g.48gb (20261217_other_models)": E7 / "20261217_other_models/raw_qwen"},
                    "gemma4": {"E7 Gemma4 run, 1g.24gb (20261217_main)": E7 / "20261217_main/raw",
                               "E7 Gemma4 run, 2g.48gb (20261217_other_models)": E7 / "20261217_other_models/raw_gemma4"}}[key]
            for ref_name, folder in refs.items():
                ref = {}
                for line in open(folder / f"{key}__c07__monokai_dark__fs20__wrap80__lnon.jsonl"):
                    r = json.loads(line); ref[(r["pair_id"], r["order"])] = r
                for parser in ("strict", "lenient"):
                    same = defaultdict(int)
                    for (scr, pid, order), r in calls.items():
                        if scr != "original" or pid not in g:   # dornfix
                            continue
                        x = ref[(pid, order)]
                        assert x["snippet_first"] == r["snippet_first"]
                        same[r["language"]] += r[parser + "_choice"] == x[parser + "_choice"]
                    for lang in LANGS:
                        row = one(rep, model=name, reference=ref_name, parser=parser, language=lang)
                        cmp(row["same_chosen_snippet"], same[lang], (name, ref_name, parser, lang))
    print(f"compared {n_checked} numbers; max abs deviation {worst:.3g}")
    print("E10_CHECK_OK")


if __name__ == "__main__":
    main()
