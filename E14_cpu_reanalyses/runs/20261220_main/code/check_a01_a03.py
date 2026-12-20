#!/usr/bin/env python3
"""Independent recomputation of the A01 and A03 headline counts from the raw E7 grid files.
Shares no code with a01_common.py / a01_rq4_grid.py / a03_margin_strata.py or the E7 analysis modules: plain json and
csv loops over the raw JSONL, the corrected label file and the snippet table. Checks
  A01: every row of transitions_{strict,lenient}.csv (9 cells, changed, net correct; all languages and pooled);
  A03: reversal and flip counts per baseline-|c| tercile (strata_tercile_*.csv), joint-accepted tercile counts
       (strata_joint_tercile_*.csv) and screening counts (screening_*.csv), both parsers, five judges.
Writes analysis/A01/independent_check.log and analysis/A03/independent_check.log; prints E14_CHECK_A01_A03_OK."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(_REPRO_ROOT + "")
E7 = ROOT / "E7_rq2_fullgrid_gemma4/runs"
RAW = {"qwen": E7 / "20261217_other_models/raw_qwen", "gemma4": E7 / "20261217_other_models/raw_gemma4",
       "internvl3_5": E7 / "20261217_other_models/raw_internvl3_5", "gemma": E7 / "20261217_other_models/raw_gemma",
       "qwen3": E7 / "20261219_qwen3_24gb/raw"}
NAME = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B", "gemma": "Gemma-3-12B",
        "qwen3": "Qwen3-VL-8B"}
OUT = ROOT / "E14_cpu_reanalyses/runs/20261220_main/analysis"
BASE = "monokai_dark__fs20__wrap80__lnon"


def rd(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def tercile_of(vals):
    """value-based terciles: low <= q(1/3) < mid <= q(2/3) < high (linear-interpolated quantiles)"""
    v = np.array(vals, dtype=float)
    a, b = np.quantile(v, 1 / 3), np.quantile(v, 2 / 3)
    return ["low" if x <= a else "mid" if x <= b else "high" for x in v]


def main():
    lines, bad = [], [0]

    def log(m=""):
        print(m, flush=True); lines.append(str(m))

    def eq(what, got, want):
        if int(got) != int(want):
            bad[0] += 1
            if bad[0] <= 30:
                log(f"MISMATCH {what}: recomputed {got} vs file {want}")
    gold, lang_of = {}, {}
    for r in rd(ROOT / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv"):
        gold[r["protocol_pair_id"]] = r["human_preference"]; lang_of[r["protocol_pair_id"]] = r["language"]
    log(f"pairs {len(gold)}")
    files = {p: {"tr": rd(OUT / f"A01/transitions_{p}.csv"), "st": rd(OUT / f"A03/strata_tercile_{p}.csv"),
                 "jt": rd(OUT / f"A03/strata_joint_tercile_{p}.csv"), "sc": rd(OUT / f"A03/screening_{p}.csv")}
             for p in ("strict", "lenient")}
    n_checked = defaultdict(int)
    for key in RAW:
        # (condition, pair) -> {"AB": (sel_strict, sel_lenient, margin), "BA": ...}
        D = defaultdict(dict)
        for f in sorted(RAW[key].glob(f"{key}__c*.jsonl")):
            if f.name.endswith(".errors.jsonl"):
                continue
            for line in open(f):
                r = json.loads(line)
                if r["pair_id"] not in gold:
                    continue
                pick = lambda ch: r["snippet_first"] if ch == "A" else (r["snippet_second"] if ch == "B" else None)  # noqa: E731
                D[(r["condition"], r["pair_id"])][r["order"]] = (pick(r["strict_choice"]), pick(r["lenient_choice"]),
                                                                  r["effective_margin"], r["snippet_first"])
        conds = sorted({c for c, _ in D})
        assert len(conds) == 17 and len(D) == 17 * len(gold), (key, len(conds), len(D))
        pids = sorted(gold)

        def cval(cnd, p):
            ab, ba = D[(cnd, p)]["AB"][2], D[(cnd, p)]["BA"][2]
            return 0.0 if ab is None or ba is None else (ab - ba) / 2

        absc = [abs(cval(BASE, p)) for p in pids]
        terc = dict(zip(pids, tercile_of(absc)))
        for pi, parser in enumerate(("strict", "lenient")):
            def state(cnd, p):
                s1, s2 = D[(cnd, p)]["AB"][pi], D[(cnd, p)]["BA"][pi]
                if s1 is None or s2 is None or s1 != s2:
                    return "deferred", None
                return ("correct" if s1 == gold[p] else "incorrect"), s1
            st = {c: {p: state(c, p) for p in pids} for c in conds}
            # ---- A01 transitions ----
            for row in files[parser]["tr"]:
                if row["model"] != NAME[key]:
                    continue
                a, b, lg = row["cond_from"], row["cond_to"], row["language"]
                cnt = defaultdict(int)
                for p in pids:
                    if lg == "all" or lang_of[p] == lg:
                        cnt[(st[a][p][0], st[b][p][0])] += 1
                for x in ("correct", "incorrect", "deferred"):
                    for y in ("correct", "incorrect", "deferred"):
                        eq(f"{key} {parser} {a}->{b} {lg} {x}_to_{y}", cnt[(x, y)], row[f"{x}_to_{y}"])
                eq(f"{key} {parser} {a}->{b} {lg} changed", sum(v for k, v in cnt.items() if k[0] != k[1]), row["changed"])
                nc = sum(v for k, v in cnt.items() if k[1] == "correct") - sum(v for k, v in cnt.items() if k[0] == "correct")
                eq(f"{key} {parser} {a}->{b} {lg} net_correct", nc, row["net_correct"])
                n_checked["A01 transition rows"] += 1
            # ---- A03 per-pair reversal / flip indicators ----
            rev, joint, flips = {}, {}, {}
            for c in conds:
                if c == BASE:
                    continue
                for p in pids:
                    sb, sc_ = st[BASE][p][1], st[c][p][1]
                    joint[(c, p)] = sb is not None and sc_ is not None
                    rev[(c, p)] = joint[(c, p)] and sb != sc_
                    flips[(c, p)] = sum(1 for o in ("AB", "BA") if D[(BASE, p)][o][pi] is not None and D[(c, p)][o][pi] is not None
                                        and D[(BASE, p)][o][pi] != D[(c, p)][o][pi])
            for row in files[parser]["st"]:
                if row["model"] != NAME[key]:
                    continue
                c, s = row["condition"], row["stratum"]
                sel = [p for p in pids if s == "all" or terc[p] == s]
                eq(f"{key} {parser} {c} {s} n_pairs", len(sel), row["n_pairs"])
                eq(f"{key} {parser} {c} {s} reversals", sum(rev[(c, p)] for p in sel), row["reversals"])
                eq(f"{key} {parser} {c} {s} joint", sum(joint[(c, p)] for p in sel), row["reversals_den"])
                eq(f"{key} {parser} {c} {s} flips", sum(flips[(c, p)] for p in sel), row["flips"])
                n_checked["A03 tercile rows"] += 1
            jt = defaultdict(dict)
            for c in {r["condition"] for r in files[parser]["jt"]}:
                jp = [p for p in pids if joint[(c, p)]]
                jt[c] = dict(zip(jp, tercile_of([abs(cval(BASE, p)) for p in jp])))
            for row in files[parser]["jt"]:
                if row["model"] != NAME[key]:
                    continue
                c, s = row["condition"], row["stratum"]
                eq(f"{key} {parser} {c} joint {s} n", sum(1 for v in jt[c].values() if v == s), row["joint_accepted"])
                eq(f"{key} {parser} {c} joint {s} rev", sum(rev[(c, p)] for p, v in jt[c].items() if v == s), row["reversals"])
                n_checked["A03 joint-tercile rows"] += 1
            for row in files[parser]["sc"]:
                if row["model"] != NAME[key]:
                    continue
                c, k = row["condition"], int(row["keep_top_pct"])
                cut = np.quantile(np.array(absc), 1 - k / 100)
                keep = {p: v >= cut for p, v in zip(pids, absc)}
                eq(f"{key} {parser} {c} top{k} kept", sum(keep.values()), row["kept_pairs"])
                eq(f"{key} {parser} {c} top{k} removed", sum(rev[(c, p)] and not keep[p] for p in pids), row["reversals_removed"])
                eq(f"{key} {parser} {c} top{k} flips removed", sum(flips[(c, p)] for p in pids if not keep[p]), row["flips_removed"])
                n_checked["A03 screening rows"] += 1
        log(f"{NAME[key]}: done (mismatches so far {bad[0]})")
    log(f"rows checked: {dict(n_checked)}; mismatches {bad[0]}")
    ok = bad[0] == 0 and all(v > 0 for v in n_checked.values()) and len(n_checked) == 4
    text = "\n".join(lines) + ("\nE14_CHECK_A01_A03_OK\n" if ok else "\nE14_CHECK_A01_A03_FAIL\n")
    for d in ("A01", "A03"):
        (OUT / d / "independent_check.log").write_text(text)
    print("E14_CHECK_A01_A03_OK" if ok else "E14_CHECK_A01_A03_FAIL")


if __name__ == "__main__":
    main()
