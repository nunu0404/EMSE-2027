#!/usr/bin/env python3
"""Independent recomputation for e9_analyze.py (shares no code with it; standard library + csv/json only).
Checks: per-transcript token F1 (4,416), equal-weight language means and baseline contrasts, archived verdict states
(accepted / correct per screen), the 3 x 3 state transitions baseline -> sigma 1, 2, 4 with their mean lower-F1 values
(equal-weight language means, as reported).
DORNFIX copy of ../e9_independent_check.py (changes marked DORNFIX): label files from the directory in LABEL_DIR, the
analysis folder from --out, pair counts from the label file; archive references are compared where the analysis
wrote them, and the label-free all-pairs check (archived_totals_check_all_pairs.csv) is recomputed.
usage: LABEL_DIR=<dir> e9_independent_check.py --out <analysis_dornfix|analysis_dornfix_original>
Prints E9_CHECK_OK."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

RUN = Path(__file__).resolve().parents[2]  # DORNFIX: copy lives in code/dornfix/
PKG = Path(_REPRO_ROOT + "/original_archive")
RQ = PKG / "results/rq2_reliability"
LABEL_DIR = Path(os.environ["LABEL_DIR"])  # DORNFIX
_ap = argparse.ArgumentParser(); _ap.add_argument("--out", required=True)  # DORNFIX
A = RUN / _ap.parse_args().out  # DORNFIX: was RUN / "analysis"
MODELS = {"internvl3": "InternVL3-8B", "gemma4": "Gemma4-12B"}
LANGS = ("java", "python", "cuda")
BASE = "monokai_dark__fs20__wrap80__lnon"
SIG = {BASE: 0, "gaussian_sigma_1": 1, "gaussian_sigma_2": 2, "gaussian_sigma_4": 4}
PAT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\sA-Za-z_0-9]")
checked = 0
worst = 0.0


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def same(a, b, what, tol=1e-9):
    global checked, worst
    d = abs(float(a) - float(b)); worst = max(worst, d); checked += 1
    assert d <= tol, (what, a, b)


def f1(src, hyp):
    a, b = Counter(PAT.findall(src)), Counter(PAT.findall(hyp))
    inter = sum(min(n, b[t]) for t, n in a.items())
    tot = sum(a.values()) + sum(b.values())
    return 2 * inter / tot if tot else 0.0


def main():
    snip = {r["rq0_id"]: r for r in rows(LABEL_DIR / "snippets_552_with_human_ratings.csv")}  # DORNFIX: LABEL_DIR
    T = {(r["model"], r["rq0_id"], int(r["sigma_px"])): r for r in rows(A / "transcript_level.csv")}
    assert len(T) == 4416
    f1s = {}
    for key, name in MODELS.items():
        n = 0
        for line in open(RUN / f"raw/{key}__main_{key}.jsonl"):
            r = json.loads(line); n += 1
            sid, s = r["rq0_id"], int(r["sigma_px"])
            v = f1(snip[sid]["raw_code"], r["raw_output"])
            f1s[(name, sid, s)] = v
            same(T[(name, sid, s)]["token_f1"], v, ("f1", name, sid, s))
        assert n == 2208
    # equal-weight language means and contrasts against the baseline
    summ = {(r["model"], r["metric"], int(r["sigma_px"])): r for r in rows(A / "transcript_summary.csv")}
    con = {(r["model"], r["metric"], r["contrast"]): r for r in rows(A / "transcript_contrasts.csv")}
    lang_of = {sid: snip[sid]["language"] for sid in snip}
    means = {}
    for name in MODELS.values():
        for s in (0, 1, 2, 4):
            per = {}
            for l in LANGS:
                v = [f1s[(name, sid, s)] for sid in snip if lang_of[sid] == l]
                per[l] = sum(v) / len(v)
                same(summ[(name, "token_f1", s)][l], per[l], ("mean", name, s, l))
            means[(name, s)] = sum(per.values()) / 3
            same(summ[(name, "token_f1", s)]["mean"], means[(name, s)], ("mean", name, s))
        for s in (1, 2, 4):
            same(con[(name, "token_f1", f"sigma{s}-baseline")]["diff"], means[(name, s)] - means[(name, 0)], ("contrast", name, s))
    # archived verdicts -> states
    pairs = {r["protocol_pair_id"]: r for r in rows(LABEL_DIR / "rq2_pairs_3000_seed42.csv")}  # DORNFIX: LABEL_DIR
    spec = {r["protocol_pair_id"]: r for r in rows(RUN.parents[1] / "inputs/pairs.csv")}  # DORNFIX: all 3,000 pairs, no labels
    assert len(spec) == 3000 and len(pairs) == len(list(rows(LABEL_DIR / "rq2_pairs_3000_seed42.csv"))) and set(pairs) <= set(spec)  # DORNFIX
    n_full = Counter(p["language"] for p in spec.values()); n_kept = Counter(p["language"] for p in pairs.values())  # DORNFIX
    votes = {name: {} for name in MODELS.values()}

    def put(name, cond, pid, order, first, second, choice):
        if cond not in SIG:
            return
        k = (SIG[cond], pid, order)
        assert k not in votes[name]
        votes[name][k] = first if choice == "A" else second if choice == "B" else None
    for f in RQ.glob("raw_inference/*/raw/OpenGV*full_20260721.jsonl"):
        for line in open(f):
            j = json.loads(line)
            put("InternVL3-8B", j["condition"], j["pair_id"], j["order"], j["snippet_first"], j["snippet_second"], j["parsed_choice"])
    for r in rows(RQ / "reduced_grid_3models/gemma4/pair_level/Gemma4-12B_pair_level.csv"):
        put("Gemma4-12B", r["condition"], r["pair_id"], "AB", r["snippet_first_ab"], r["snippet_second_ab"], r["parsed_choice_ab"])
        put("Gemma4-12B", r["condition"], r["pair_id"], "BA", r["snippet_first_ba"], r["snippet_second_ba"], r["parsed_choice_ba"])
    for line in open(RQ / "reduced_grid_extensions/blur12_extension/raw_calls/gemma4_blur12_raw.jsonl"):
        j = json.loads(line)
        put("Gemma4-12B", j["condition"], j["pair_id"], j["order"], j["snippet_first"], j["snippet_second"], j["parsed_choice"])
    trans = defaultdict(dict)
    for r in rows(A / "transitions.csv"):
        if r["subset_kind"] == "all":
            trans[(r["model"], int(r["to_sigma_px"]))][(r["state_baseline"], r["state_blurred"])] = r
    totals = {}
    for name in MODELS.values():
        assert len(votes[name]) == 24000, (name, len(votes[name]))
        state = {}
        for s in (0, 1, 2, 4):
            for pid, p in pairs.items():
                a, b = votes[name][(s, pid, "AB")], votes[name][(s, pid, "BA")]
                if a is not None and b is not None and a == b:
                    st = "correct" if a == p["human_preference"] else "wrong"
                else:
                    st = "deferred"
                state[(s, pid)] = st
                for l in (p["language"], "all"):
                    acc, cor = totals.get((name, s, l), (0, 0))
                    totals[(name, s, l)] = (acc + (st != "deferred"), cor + (st == "correct"))
        for s in (1, 2, 4):
            cells = defaultdict(list)
            for pid, p in pairs.items():
                lo0 = min(f1s[(name, p["snippet_i"], 0)], f1s[(name, p["snippet_j"], 0)])
                lo1 = min(f1s[(name, p["snippet_i"], s)], f1s[(name, p["snippet_j"], s)])
                cells[(state[(0, pid)], state[(s, pid)])].append((p["language"], lo0, lo1))
            for k, v in cells.items():
                r = trans[(name, s)][k]
                same(r["n_pairs"], len(v), ("n", name, s, k))
                # reported values are equal-weight means of the per-language means (languages with pairs only)
                for col, pos in (("min_f1_baseline", 1), ("min_f1_blurred", 2)):
                    per = [[x[pos] for x in v if x[0] == l] for l in LANGS]
                    per = [sum(q) / len(q) for q in per if q]
                    same(r[col], sum(per) / len(per), (col, name, s, k))
            assert sum(len(v) for v in cells.values()) == len(pairs)  # DORNFIX: was 3000
    n_cells = 0
    n_ref = 0  # DORNFIX
    for r in rows(A / "archived_totals_check.csv"):
        k = (r["model"], int(r["sigma_px"]), r["language"])
        same(r["n"], n_kept[r["language"]], ("n", k))  # DORNFIX
        # DORNFIX: an archive reference must be present exactly for languages whose pair set is complete
        has_ref = r["archived_accepted"] != ""
        assert has_ref == (n_kept[r["language"]] == n_full[r["language"]]) and has_ref == (r["archived_correct"] != ""), k
        n_ref += has_ref
        for col, i in (("accepted", 0), ("correct", 1), ("archived_accepted", 0), ("archived_correct", 1)):
            if col.startswith("archived") and not has_ref:  # DORNFIX
                continue
            same(r[col], totals[k][i], (col, k))
        n_cells += 1
    assert n_cells == 24, n_cells
    # DORNFIX: label-free check: accepted over all 3,000 spec pairs from the raw archived verdicts
    n_all = 0
    for r in rows(A / "archived_totals_check_all_pairs.csv"):
        name, s, l = r["model"], int(r["sigma_px"]), r["language"]
        acc = sum(1 for pid, p in spec.items() if p["language"] == l and votes[name][(s, pid, "AB")] is not None
                  and votes[name][(s, pid, "AB")] == votes[name][(s, pid, "BA")])
        same(r["n_all_pairs"], n_full[l], ("n_all", name, s, l))
        same(r["accepted_all_pairs"], acc, ("acc_all", name, s, l))
        same(r["archived_accepted"], acc, ("archived_all", name, s, l))
        n_all += 1
    assert n_all == 24, n_all
    print(f"archive reference compared in {n_ref} of {n_cells} cells; label-free all-pairs cells {n_all}")  # DORNFIX
    for k, v in sorted(totals.items()):
        if k[2] == "all":
            print("totals", k[:2], "accepted", v[0], "correct", v[1])
    print(f"compared {checked} numbers; max abs deviation {worst:.3g}")
    print("E9_CHECK_OK")


if __name__ == "__main__":
    main()
