#!/usr/bin/env python3
"""Java selection check (protocol section 4, amendments J and J2): full-eligible sample vs control sample.

For every model with complete raw/<model>__java_text.jsonl and raw/<model>__java_image.jsonl (8,736 records each):
deferral S, conditional accuracy, overall correct rate E, score-average accuracy D per sample x arm x subset;
image - text within sample; full - control; difference in differences. One snippet-cluster bootstrap draw over the
421 Java snippets gives common pair weights (product of the two multiplicities) for both samples and both arms.
Named contrast (family J, Holm over the models run): DiD of E, all strata, last-verdict parser.
Usage: j_analyze.py <out_dir> [--draws 10000] [--raw DIR]
       j_analyze.py <out_dir> --selftest <scratch dir outside the run>   (fabricated outputs; code-path test only)
"""
import argparse, csv, json, os, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
MODELS = ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]
SEED = 20261221
N_CALLS, N_PAIRS, N_SHARED = 8736, 4368, 1632
STRICT = re.compile(r"FINAL_VERDICT: ([AB])")
LAST = re.compile(r"FINAL_VERDICT\W{0,3}([AB])\b")
EARLIER = {"E15_G1_main_P0_w80_image": lambda m: RUN / f"raw/{m}__g1_main.jsonl",
           "E2_p0_unchanged_first_label_A": lambda m: ROOT / f"E2_E6/E2/runs/20261217_p0_unchanged/raw/{m}__e2_calls.jsonl"}
PAIRED = ROOT / "E1_text_vs_image/results_dornfix/paired.csv"


def parse(raw, parser):
    raw = raw or ""
    if parser == "strict":
        m = STRICT.fullmatch(raw.strip())
        return m.group(1) if m else None
    hits = LAST.findall(raw)
    return hits[-1] if hits else None


def margin(r):
    m = r.get("effective_margin")
    return m if m is not None else r.get("margin")


def truth(v): return str(v) == "True"


def load_scoring():
    rows = list(csv.DictReader(open(RUN / "analysis/J1_samples/scoring_ONLY/java_pairs_scoring.csv")))
    assert len(rows) == N_PAIRS and len({r["pair_id"] for r in rows}) == N_PAIRS
    for r in rows:
        assert r["human_preference"] in (r["snippet_i"], r["snippet_j"]), r["pair_id"]   # no tie: |dz| >= 0.2
        assert r["stratum"] in ("easy", "medium", "hard")
    return rows


def read_run(path, pairs):
    want = {p["pair_id"] for p in pairs}
    out, n = {}, 0
    for line in open(path):
        r = json.loads(line); n += 1
        assert r["pair_id"] in want and r["order"] not in out.setdefault(r["pair_id"], {}), (str(path), r["call_id"])
        out[r["pair_id"]][r["order"]] = r
    if n != N_CALLS or len(out) != N_PAIRS or any(len(v) != 2 for v in out.values()):
        return None, n
    return out, n


def outcomes(run, pairs, parser, recheck):
    """winner: 0 = snippet_i in both orders, 1 = snippet_j, 2 = deferred; reason; score-average winner (0/1/-1)."""
    n = len(pairs)
    win, why, avg = np.zeros(n, int), [], np.full(n, -1)
    for k, p in enumerate(pairs):
        w, m = [], {}
        for order in ("AB", "BA"):
            r = run[p["pair_id"]][order]
            first, second = (p["snippet_i"], p["snippet_j"]) if order == "AB" else (p["snippet_j"], p["snippet_i"])
            assert (r["snippet_first"], r["snippet_second"]) == (first, second), r["call_id"]
            c = parse(r["raw_output"], parser)
            stored = r.get("strict_choice") if parser == "strict" else r.get("lenient_choice")
            recheck[(parser, c == stored)] += 1
            w.append(None if c is None else (first if c == "A" else second))
            m[order] = margin(r)
        if None in w:
            win[k] = 2; why.append("parse")
        elif w[0] != w[1]:
            win[k] = 2; why.append("order")
        else:
            win[k] = 0 if w[0] == p["snippet_i"] else 1; why.append("")
        if m["AB"] is not None and m["BA"] is not None:
            c = (m["AB"] - m["BA"]) / 2          # > 0: snippet_i (label A in order AB, label B in order BA)
            avg[k] = 0 if c > 0 else 1 if c < 0 else -1
    return win, why, avg


def boot_sums(V, pairs, draws, chunk=500):
    """Weighted sums of the rows of V (K x pairs) for every bootstrap draw -> (draws x K)."""
    rng = np.random.default_rng(SEED)
    sn = sorted({s for p in pairs for s in (p["snippet_i"], p["snippet_j"])})
    assert len(sn) == 421, len(sn)
    pos = {s: n for n, s in enumerate(sn)}
    a = np.array([pos[p["snippet_i"]] for p in pairs]); b = np.array([pos[p["snippet_j"]] for p in pairs])
    out = np.empty((draws, V.shape[0]))
    for s in range(0, draws, chunk):
        cnt = rng.multinomial(len(sn), np.full(len(sn), 1 / len(sn)), size=min(chunk, draws - s)).astype(float)
        out[s:s + chunk] = (cnt[:, a] * cnt[:, b]) @ V.T
    return out


def ci(bs):
    bs = bs[~np.isnan(bs)]
    return (np.nan, np.nan) if not len(bs) else tuple(np.percentile(bs, [2.5, 97.5]))


def pval(bs):
    bs = bs[~np.isnan(bs)]
    return min(1.0, 2 * min((bs <= 0).sum() + 1, (bs >= 0).sum() + 1) / (len(bs) + 1))


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[k])); out[k] = run
    return out


def fabricate(dst, pairs):
    """Self-test only: outputs from a fixed RNG, written outside the run directory."""
    dst = Path(dst).resolve()
    assert RUN.resolve() not in dst.parents and dst != RUN.resolve(), "self-test directory must be outside the run"
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    for m in ("qwen", "gemma4"):
        for arm in ("text", "image"):
            with open(dst / f"{m}__java_{arm}.jsonl", "w") as fh:
                for line in open(RUN / f"calls/java_{arm}.jsonl"):
                    c = json.loads(line); mg = float(np.round(rng.normal(0.3, 2), 3))
                    ch = "A" if mg > 0 else "B"
                    u = rng.random()
                    raw = f"FINAL_VERDICT: {ch}" if u > .08 else (f"I think.\nFINAL_VERDICT: {ch}" if u > .03 else "no verdict")
                    rec = {"call_id": c["call_id"], "model_key": m, **c["meta"], "raw_output": raw,
                           "strict_choice": parse(raw, "strict"), "lenient_choice": parse(raw, "last"),
                           "margin": None if u < .01 else (0.0 if u < .02 else mg)}
                    fh.write(json.dumps(rec) + "\n")
    return dst


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--raw", default=str(RUN / "raw")); ap.add_argument("--selftest", default=None)
    a = ap.parse_args()
    pairs = load_scoring()
    raw_dir = Path(a.raw)
    if a.selftest:
        raw_dir = fabricate(a.selftest, pairs)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n = len(pairs)
    in_full = np.array([truth(p["in_full"]) for p in pairs]); in_ctl = np.array([truth(p["in_control"]) for p in pairs])
    assert in_full.sum() == 3000 and in_ctl.sum() == 3000 and (in_full & in_ctl).sum() == N_SHARED
    nnew = np.array([int(p["n_new_snippets"]) for p in pairs])
    assert ((in_full & in_ctl) == (in_full & (nnew == 0))).all() and (nnew[in_ctl] == 0).all()
    strat = np.array([p["stratum"] for p in pairs]); rel = np.array([p["source_relation"] for p in pairs])
    pref = np.array([0 if p["human_preference"] == p["snippet_i"] else 1 for p in pairs])
    for s, msk in (("full", in_full), ("control", in_ctl)):
        assert all((msk & (strat == g)).sum() == 1000 for g in ("easy", "medium", "hard")), s
    SAMPLES = {"full_eligible": in_full, "control": in_ctl}
    SUBSETS = {"all": np.ones(n, bool), "easy": strat == "easy", "medium": strat == "medium", "hard": strat == "hard",
               "new_snippets_0": nnew == 0, "new_snippets_1": nnew == 1, "new_snippets_2": nnew == 2,
               "same_source": rel == "same_source", "cross_source": rel == "cross_source"}
    METRICS = ["S_deferred", "E_overall_correct", "D_score_average", "conditional_accuracy"]

    recheck, inventory, runs = Counter(), [], {}
    for m in MODELS:
        got = {}
        for arm in ("text", "image"):
            f = raw_dir / f"{m}__java_{arm}.jsonl"
            row = {"model": m, "arm": arm, "path": os.path.relpath(f, ROOT), "status": "missing", "records": 0, "device": "", "sessions": ""}
            if f.exists():
                r, cnt = read_run(f, pairs)
                row.update(status="complete" if r else "incomplete", records=cnt)
                man = Path(str(f).replace(".jsonl", ".manifest.json"))
                if man.exists():
                    mm = json.load(open(man))
                    row["device"] = "; ".join(sorted({f"{s['environment'].get('cuda_device_name')} {s['environment'].get('cuda_total_memory_mib')} MiB"
                                                      for s in mm["sessions"]}))
                    row["sessions"] = len(mm["sessions"])
                if r:
                    got[arm] = r
            inventory.append(row)
        if len(got) == 2:
            runs[m] = got

    def dump(name, rows):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(out / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(rows)
    dump("run_inventory.csv", inventory)

    # indicator vectors: one row per (parser, model, arm, quantity)
    vec, names, per = [], {}, {}
    def reg(key, v):
        names[key] = len(vec); vec.append(v.astype(float))
    for nm, sm in SAMPLES.items():
        for g, gm in SUBSETS.items():
            reg(("den", nm, g), sm & gm)
    for parser in ("last", "strict"):
        for m, got in runs.items():
            for arm in ("text", "image"):
                win, why, avg = outcomes(got[arm], pairs, parser, recheck)
                acc = win != 2
                per[(parser, m, arm)] = {"win": win, "why": np.array(why), "acc": acc, "acc_ok": acc & (win == pref),
                                         "avg_ok": avg == pref, "avg_undecided": avg == -1}
                for nm, sm in SAMPLES.items():
                    for g, gm in SUBSETS.items():
                        k = sm & gm
                        reg((parser, m, arm, nm, g, "def"), k & ~acc); reg((parser, m, arm, nm, g, "acc"), k & acc)
                        reg((parser, m, arm, nm, g, "ok"), k & per[(parser, m, arm)]["acc_ok"])
                        reg((parser, m, arm, nm, g, "avg"), k & per[(parser, m, arm)]["avg_ok"])
    V = np.array(vec)
    PT = V.sum(axis=1)[None, :]
    BS = boot_sums(V, pairs, a.draws) if runs else np.zeros((a.draws, len(vec)))

    def val(S, parser, m, arm, nm, g, metric):
        den = S[:, names[("den", nm, g)]]
        q = {"S_deferred": "def", "E_overall_correct": "ok", "D_score_average": "avg", "conditional_accuracy": "ok"}[metric]
        if metric == "conditional_accuracy":
            den = S[:, names[(parser, m, arm, nm, g, "acc")]]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, S[:, names[(parser, m, arm, nm, g, q)]] / den, np.nan)

    cells, diffs, contrasts = [], [], []
    for parser in ("last", "strict"):
        for m in runs:
            for nm, sm in SAMPLES.items():
                for g, gm in SUBSETS.items():
                    k = sm & gm
                    if not k.any():
                        continue
                    for arm in ("text", "image"):
                        d = per[(parser, m, arm)]
                        row = {"parser": parser, "model": m, "sample": nm, "subset": g, "arm": arm, "n_pairs": int(k.sum()),
                               "accepted": int((k & d["acc"]).sum()), "deferred_parse": int((k & (d["why"] == "parse")).sum()),
                               "deferred_order": int((k & (d["why"] == "order")).sum()),
                               "accepted_correct": int((k & d["acc_ok"]).sum()), "score_average_correct": int((k & d["avg_ok"]).sum()),
                               "score_average_zero_or_missing": int((k & d["avg_undecided"]).sum())}
                        for mt in METRICS:
                            lo, hi = ci(val(BS, parser, m, arm, nm, g, mt))
                            row.update({mt: val(PT, parser, m, arm, nm, g, mt)[0], mt + "_ci_lo": lo, mt + "_ci_hi": hi})
                        cells.append(row)
                    for mt in METRICS:
                        f = lambda S: val(S, parser, m, "image", nm, g, mt) - val(S, parser, m, "text", nm, g, mt)
                        lo, hi = ci(f(BS))
                        diffs.append({"parser": parser, "model": m, "kind": "image - text", "sample": nm, "subset": g, "arm": "",
                                      "metric": mt, "diff": f(PT)[0], "ci_lo": lo, "ci_hi": hi, "p_raw_descriptive": pval(f(BS))})
            for g in ("all", "easy", "medium", "hard"):
                for mt in METRICS:
                    for arm in ("text", "image"):
                        f = lambda S: val(S, parser, m, arm, "full_eligible", g, mt) - val(S, parser, m, arm, "control", g, mt)
                        lo, hi = ci(f(BS))
                        diffs.append({"parser": parser, "model": m, "kind": "full - control", "sample": "", "subset": g, "arm": arm,
                                      "metric": mt, "diff": f(PT)[0], "ci_lo": lo, "ci_hi": hi, "p_raw_descriptive": pval(f(BS))})
                    f = lambda S: ((val(S, parser, m, "image", "full_eligible", g, mt) - val(S, parser, m, "text", "full_eligible", g, mt))
                                   - (val(S, parser, m, "image", "control", g, mt) - val(S, parser, m, "text", "control", g, mt)))
                    lo, hi = ci(f(BS))
                    named = g == "all" and mt == "E_overall_correct"
                    contrasts.append({"parser": parser, "model": m, "subset": g, "metric": mt,
                                      "family": ("J" if parser == "last" else "J (single-line parser, sensitivity)") if named else "descriptive",
                                      "image_minus_text_full": (val(PT, parser, m, "image", "full_eligible", g, mt) - val(PT, parser, m, "text", "full_eligible", g, mt))[0],
                                      "image_minus_text_control": (val(PT, parser, m, "image", "control", g, mt) - val(PT, parser, m, "text", "control", g, mt))[0],
                                      "diff_in_diff": f(PT)[0], "ci_lo": lo, "ci_hi": hi, "p_raw": pval(f(BS))})
        fam = [r for r in contrasts if r["parser"] == parser and r["family"].startswith("J")]
        if fam:
            for r, h in zip(fam, holm(np.array([r["p_raw"] for r in fam]))):
                r["p_holm"] = h; r["family_size"] = len(fam)
    dump("cells.csv", cells); dump("differences.csv", diffs); dump("diff_in_diff.csv", contrasts)

    # identical earlier requests, compared as repeats (never substituted)
    rep = []
    shared = list(csv.DictReader(open(RUN / "calls/java_shared_requests.csv")))
    for m, got in runs.items():
        new = {r["call_id"]: r for arm in got for v in got[arm].values() for r in v.values()}
        for src in sorted({s["existing_file"] for s in shared}):
            f = EARLIER[src](m)
            for arm in ("text", "image"):
                sel = [s for s in shared if s["existing_file"] == src and s["arm"] == arm]
                if not sel:
                    continue
                row = {"model": m, "earlier_source": src, "arm": arm, "requests": len(sel), "earlier_file": os.path.relpath(f, ROOT), "located": 0,
                       "raw_output_identical": 0, "last_verdict_identical": 0, "margin_identical": 0, "max_abs_margin_diff": ""}
                if f.exists():
                    need = {s["existing_call_id"] for s in sel}
                    old = {}
                    for line in open(f):
                        r = json.loads(line)
                        if r["call_id"] in need:
                            old[r["call_id"]] = r
                    dm = []
                    for s in sel:
                        if s["existing_call_id"] in old and s["call_id"] in new:
                            u, v = new[s["call_id"]], old[s["existing_call_id"]]
                            row["located"] += 1
                            row["raw_output_identical"] += u["raw_output"] == v["raw_output"]
                            row["last_verdict_identical"] += parse(u["raw_output"], "last") == parse(v["raw_output"], "last")
                            if margin(u) is not None and margin(v) is not None:
                                row["margin_identical"] += margin(u) == margin(v); dm.append(abs(margin(u) - margin(v)))
                    row["max_abs_margin_diff"] = max(dm) if dm else ""
                rep.append(row)
    dump("shared_request_repeats.csv", rep)

    # reference: the existing 2,809 Java pairs (earlier runs; other pair set, strata and possibly device; not a repeat)
    ref, ovl = [], []
    if PAIRED.exists() and runs:
        old = {}
        for r in csv.DictReader(open(PAIRED)):
            if r["language"] == "java" and r["model_key"] in runs:
                old.setdefault(r["model_key"], []).append(r)
        key = {frozenset((p["snippet_i"], p["snippet_j"])): k for k, p in enumerate(pairs)}
        for m, rows in old.items():
            for arm, col in (("text", "text"), ("image", "image_rerun")):
                nn = len(rows)
                ref.append({"model": m, "arm": arm, "source": f"E1 results_dornfix paired.csv ({col}), stored parser", "n_pairs": nn,
                            "S_deferred": sum(not truth(r[col + "_accepted"]) for r in rows) / nn,
                            "E_overall_correct": sum(truth(r[col + "_accepted_correct"]) for r in rows) / nn,
                            "D_score_average": sum(truth(r[col + "_avg_correct"]) for r in rows) / nn})
                d = per[("last", m, arm)]
                for nm, sm in SAMPLES.items():
                    both = same = accb = rev = 0
                    for r in rows:
                        k = key.get(frozenset((r["snippet_i"], r["snippet_j"])))
                        if k is None or not sm[k]:
                            continue
                        both += 1
                        ow = 2
                        if truth(r[col + "_accepted"]):
                            ow = 0 if r[col + "_choice_AB"] == pairs[k]["snippet_i"] else 1
                        same += ow == d["win"][k]
                        if ow != 2 and d["win"][k] != 2:
                            accb += 1; rev += ow != d["win"][k]
                    ovl.append({"model": m, "arm": arm, "sample": nm, "pairs_also_in_existing_2809": both, "same_outcome": same,
                                "accepted_in_both": accb, "reversed": rev})
    dump("reference_existing_2809.csv", ref); dump("overlap_with_existing_pairs.csv", ovl)

    json.dump({"selftest_fabricated_outputs": bool(a.selftest), "draws": a.draws, "seed": SEED, "raw_dir": os.path.relpath(raw_dir, ROOT),
               "models_analysed": list(runs), "models_skipped": [m for m in MODELS if m not in runs],
               "pairs_union": n, "shared_pairs": int((in_full & in_ctl).sum()),
               "shared_pairs_scored_from_the_same_output": True,
               "parser_recheck": {f"{k[0]}_{'agree' if k[1] else 'DISAGREE'}_with_stored": v for k, v in recheck.items()},
               "family_J": "per model: (image - text E, full-eligible) - (image - text E, control); all strata pooled; "
                           "last-verdict parser; Holm over the models analysed"}, open(out / "summary.json", "w"), indent=1)
    print("J_ANALYZE_OK" if not a.selftest else "J_SELFTEST_OK (fabricated outputs, not results)", len(runs), "models")


if __name__ == "__main__":
    main()
