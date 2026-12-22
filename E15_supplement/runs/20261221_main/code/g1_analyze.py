#!/usr/bin/env python3
"""G1 analysis (protocol section 3): repeated requests and P0/P1 width sensitivity on the 883 pairs.

Reads only raw outputs of this run plus, as labelled references, the earlier grid outputs of the same P0 requests.
No rating or label is read: every quantity here is a stability quantity (same snippet / other snippet / deferred).
Usage: g1_analyze.py <out_dir> [--draws 10000]
"""
import argparse, csv, glob, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
E7 = ROOT / "E7_rq2_fullgrid_gemma4/runs"
GRID = E7 / "20261217_other_models"
EARLIER = {"qwen": GRID / "raw_qwen", "gemma4": GRID / "raw_gemma4", "internvl3_5": GRID / "raw_internvl3_5",
           "gemma": GRID / "raw_gemma", "qwen3": E7 / "20261219_qwen3_24gb/raw"}
COND = {80: "monokai_dark__fs20__wrap80__lnon", 60: "monokai_dark__fs20__wrap60__lnon"}
MODELS = ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]
SEED = 20261221
STRICT = re.compile(r"FINAL_VERDICT: ([AB])")
LAST = re.compile(r"FINAL_VERDICT\W{0,3}([AB])\b")


def parse(raw, parser):
    raw = raw or ""
    if parser == "strict":
        m = STRICT.fullmatch(raw.strip())
        return m.group(1) if m else None
    hits = LAST.findall(raw)
    return hits[-1] if hits else None


def load_pairs():
    rows = list(csv.DictReader(open(RUN / "calls/g1_pairs.csv")))
    assert len(rows) == 883
    return rows


def read_run(path, pairs, select):
    """-> {pair: {order: record}} for the records select(record) keeps; None if the file is incomplete."""
    want = {p["pair"] for p in pairs}
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["pair_id"] in want and select(r):
            assert r["order"] not in out.setdefault(r["pair_id"], {}), (path, r["call_id"])
            out[r["pair_id"]][r["order"]] = r
    if len(out) != 883 or any(len(v) != 2 for v in out.values()):
        return None
    return out


def outcomes(run, pairs, parser, recheck):
    """Per pair: 0 = snippet_i chosen in both orders, 1 = snippet_j, 2 = deferred; reason: '', 'parse', 'order'."""
    o, why = np.zeros(len(pairs), int), []
    for k, p in enumerate(pairs):
        win = []
        for order in ("AB", "BA"):
            r = run[p["pair"]][order]
            first, second = (p["snippet_i"], p["snippet_j"]) if order == "AB" else (p["snippet_j"], p["snippet_i"])
            assert (r["snippet_first"], r["snippet_second"]) == (first, second), r["call_id"]
            c = parse(r["raw_output"], parser)
            stored = r["strict_choice"] if parser == "strict" else r["lenient_choice"]
            recheck[(parser, c == stored)] += 1
            win.append(None if c is None else (first if c == "A" else second))
        if None in win:
            o[k] = 2; why.append("parse")
        elif win[0] != win[1]:
            o[k] = 2; why.append("order")
        else:
            o[k] = 0 if win[0] == p["snippet_i"] else 1; why.append("")
    return o, why


def weights(pairs, draws):
    """Snippet-cluster bootstrap weights within language: (draws x 883) pair weights; list of language index arrays."""
    rng = np.random.default_rng(SEED)
    W = np.zeros((draws, len(pairs)))
    langs = sorted({p["language"] for p in pairs})
    idx = []
    for lg in langs:
        ix = np.array([k for k, p in enumerate(pairs) if p["language"] == lg])
        sn = sorted({s for k in ix for s in (pairs[k]["snippet_i"], pairs[k]["snippet_j"])})
        pos = {s: n for n, s in enumerate(sn)}
        cnt = rng.multinomial(len(sn), np.full(len(sn), 1 / len(sn)), size=draws)
        a = np.array([pos[pairs[k]["snippet_i"]] for k in ix]); b = np.array([pos[pairs[k]["snippet_j"]] for k in ix])
        W[:, ix] = cnt[:, a] * cnt[:, b]
        idx.append(ix)
    return W, langs, idx


def rate(num, den, W, idx):
    """Language-mean of sum(w*num)/sum(w*den); point (w = 1) and bootstrap draws (NaN-aware across languages)."""
    num = num.astype(float); den = den.astype(float)
    pt = np.nanmean([num[ix].sum() / den[ix].sum() if den[ix].sum() else np.nan for ix in idx])
    per = []
    for ix in idx:
        d = W[:, ix] @ den[ix]
        with np.errstate(invalid="ignore", divide="ignore"):
            per.append(np.where(d > 0, (W[:, ix] @ num[ix]) / d, np.nan))
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bs = np.nanmean(np.array(per), axis=0)
    return pt, bs


def ci(bs):
    bs = bs[~np.isnan(bs)]
    return (np.nan, np.nan) if not len(bs) else tuple(np.percentile(bs, [2.5, 97.5]))


def pval(bs):
    bs = bs[~np.isnan(bs)]
    B = len(bs)
    return min(1.0, 2 * min((bs <= 0).sum() + 1, (bs >= 0).sum() + 1) / (B + 1))


def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[k])); out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--draws", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()
    W, langs, idx = weights(pairs, a.draws)
    ones = np.ones(len(pairs))
    recheck, runs, inventory = Counter(), {}, []

    def add(model, name, path, select, kind):
        if not Path(path).exists():
            inventory.append({"model": model, "run": name, "kind": kind, "status": "missing", "path": str(Path(path).relative_to(ROOT))}); return
        r = read_run(path, pairs, select)
        man = Path(str(path).replace(".jsonl", ".manifest.json"))
        dev = sess = ""
        if man.exists():
            m = json.load(open(man))
            dev = "; ".join(sorted({f"{s['environment'].get('cuda_device_name')} {s['environment'].get('cuda_total_memory_mib')} MiB"
                                    for s in m["sessions"]}))
            sess = len(m["sessions"])
        inventory.append({"model": model, "run": name, "kind": kind, "status": "complete" if r else "incomplete",
                          "device": dev, "sessions": sess, "path": str(Path(path).relative_to(ROOT))})
        if r:
            runs[(model, name)] = r

    for m in MODELS:
        f = RUN / f"raw/{m}__g1_main.jsonl"
        for pk in ("P0", "P1"):
            for w in (80, 60):
                add(m, f"main_{pk}w{w}", f, lambda r, pk=pk, w=w: r.get("prompt") == pk and r.get("width") == w
                    and not r["call_id"].startswith(("pilot|", "rep")), "new")
        for s in (20261222, 20261223):
            add(m, f"rep{s}_P0w80", RUN / f"raw/{m}__g1_rep_p0w80_s{s}.jsonl", lambda r: True, "new")
        add(m, "rep20261224_P1w80", RUN / f"raw/{m}__g1_rep_p1w80_s20261224.jsonl", lambda r: True, "new")
        for w in (80, 60):
            g = sorted(glob.glob(str(EARLIER[m] / f"{m}__c*__{COND[w]}.jsonl")))
            add(m, f"earlier_P0w{w}", g[0] if g else EARLIER[m] / f"{m}__{COND[w]}.jsonl",
                lambda r, w=w: r.get("condition") == COND[w], "earlier run (not a new repeat)")
    with open(out / "run_inventory.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, ["model", "run", "kind", "status", "device", "sessions", "path"]); wr.writeheader(); wr.writerows(inventory)

    # comparisons: (label, run a, run b, type)
    def comparisons(m):
        c = [("width_P0", "main_P0w80", "main_P0w60", "width change"),
             ("width_P1", "main_P1w80", "main_P1w60", "width change"),
             ("prompt_w80", "main_P0w80", "main_P1w80", "prompt change"),
             ("prompt_w60", "main_P0w60", "main_P1w60", "prompt change"),
             ("repeat_P0w80_main_vs_rep22", "main_P0w80", "rep20261222_P0w80", "same-device repeat"),
             ("repeat_P0w80_rep22_vs_rep23", "rep20261222_P0w80", "rep20261223_P0w80", "same-device repeat"),
             ("repeat_P1w80_main_vs_rep24", "main_P1w80", "rep20261224_P1w80", "same-device repeat"),
             ("earlier_P0w80_vs_main", "earlier_P0w80", "main_P0w80", "earlier run vs new run"),
             ("earlier_P0w80_vs_rep22", "earlier_P0w80", "rep20261222_P0w80", "earlier run vs new run"),
             ("earlier_width_P0", "earlier_P0w80", "earlier_P0w60", "width change (earlier run, reference)")]
        return [x for x in c if (m, x[1]) in runs and (m, x[2]) in runs]

    cond_rows, trans_rows, cmp_rows, ident_rows, contrast_rows = [], [], [], [], []
    O = {}
    for parser in ("strict", "last"):
        for (m, name), r in runs.items():
            o, why = outcomes(r, pairs, parser, recheck)
            O[(parser, m, name)] = o
            acc = (o != 2)
            pt, bs = rate(acc, ones, W, idx); lo, hi = ci(bs)
            cond_rows.append({"parser": parser, "model": m, "run": name, "n_pairs": 883, "accepted": int(acc.sum()),
                              "deferred_parse": why.count("parse"), "deferred_order": why.count("order"),
                              "coverage_langmean": pt, "ci_lo": lo, "ci_hi": hi,
                              "raw_strict_fail_calls": sum(parse(r[p["pair"]][od]["raw_output"], "strict") is None
                                                           for p in pairs for od in ("AB", "BA"))})
    store = {}
    for parser in ("strict", "last"):
        for m in MODELS:
            for label, ra, rb, typ in comparisons(m):
                x, y = O[(parser, m, ra)], O[(parser, m, rb)]
                t = np.zeros((3, 3), int)
                np.add.at(t, (x, y), 1)
                for i, li in enumerate("XYD"):
                    for j, lj in enumerate("XYD"):
                        trans_rows.append({"parser": parser, "model": m, "comparison": label, "type": typ, "from": li, "to": lj,
                                           "n": int(t[i, j])})
                changed = (x != y); both = (x != 2) & (y != 2); rev = both & (x != y)
                ch, chb = rate(changed, ones, W, idx); rv, rvb = rate(rev, both, W, idx)
                store[(parser, m, label)] = (ch, chb, changed)
                (cl, cu), (rl, ru) = ci(chb), ci(rvb)
                cmp_rows.append({"parser": parser, "model": m, "comparison": label, "type": typ, "run_a": ra, "run_b": rb,
                                 "n_pairs": 883, "outcome_changed": int(changed.sum()), "change_rate_pooled": changed.mean(),
                                 "change_rate_langmean": ch, "change_ci_lo": cl, "change_ci_hi": cu,
                                 "both_accepted": int(both.sum()), "reversals": int(rev.sum()),
                                 "reversal_rate_pooled": rev.sum() / both.sum() if both.sum() else np.nan,
                                 "reversal_rate_langmean": rv, "reversal_ci_lo": rl, "reversal_ci_hi": ru,
                                 "accepted_to_deferred": int(((x != 2) & (y == 2)).sum()),
                                 "deferred_to_accepted": int(((x == 2) & (y != 2)).sum()),
                                 "deferred_both": int(((x == 2) & (y == 2)).sum())})
                if parser == "strict":
                    A, B = runs[(m, ra)], runs[(m, rb)]
                    same_raw = same_m = n = 0; dm = []
                    for p in pairs:
                        for od in ("AB", "BA"):
                            u, v = A[p["pair"]][od], B[p["pair"]][od]; n += 1
                            same_raw += u["raw_output"] == v["raw_output"]
                            if u.get("margin") is not None and v.get("margin") is not None:
                                same_m += u["margin"] == v["margin"]; dm.append(abs(u["margin"] - v["margin"]))
                    ident_rows.append({"model": m, "comparison": label, "type": typ, "calls": n, "raw_output_identical": same_raw,
                                       "margin_identical": same_m, "margin_pairs": len(dm),
                                       "max_abs_margin_diff": max(dm) if dm else "", "median_abs_margin_diff": float(np.median(dm)) if dm else "",
                                       "input_ids_identical": sum(A[p["pair"]][od].get("input_ids_sha256") == B[p["pair"]][od].get("input_ids_sha256")
                                                                  for p in pairs for od in ("AB", "BA")),
                                       "pixel_values_identical": sum(A[p["pair"]][od].get("pixel_values_sha256") == B[p["pair"]][od].get("pixel_values_sha256")
                                                                     for p in pairs for od in ("AB", "BA"))})
        # all-four-accepted subset and named contrasts
        for m in MODELS:
            need = [f"main_{pk}w{w}" for pk in ("P0", "P1") for w in (80, 60)]
            if not all((m, n) in runs for n in need):
                continue
            o = {n: O[(parser, m, n)] for n in need}
            all4 = np.all([o[n] != 2 for n in need], axis=0)
            for pk in ("P0", "P1"):
                rev = all4 & (o[f"main_{pk}w80"] != o[f"main_{pk}w60"])
                pt, bs = rate(rev, all4, W, idx); lo, hi = ci(bs)
                cmp_rows.append({"parser": parser, "model": m, "comparison": f"width_{pk}_all4accepted", "type": "width change, pairs accepted in all four conditions",
                                 "run_a": f"main_{pk}w80", "run_b": f"main_{pk}w60", "n_pairs": int(all4.sum()), "both_accepted": int(all4.sum()),
                                 "reversals": int(rev.sum()), "reversal_rate_pooled": rev.sum() / all4.sum() if all4.sum() else np.nan,
                                 "reversal_rate_langmean": pt, "reversal_ci_lo": lo, "reversal_ci_hi": hi})
            named = [("P1 width-change - P0 width-change", "width_P1", "width_P0")]
            if (parser, m, "repeat_P0w80_main_vs_rep22") in store:
                named.insert(0, ("P0 width-change - P0 repeat-change", "width_P0", "repeat_P0w80_main_vs_rep22"))
            for cname, ka, kb in named:
                d = store[(parser, m, ka)][0] - store[(parser, m, kb)][0]
                bs = store[(parser, m, ka)][1] - store[(parser, m, kb)][1]; lo, hi = ci(bs)
                ca, cb = store[(parser, m, ka)][2], store[(parser, m, kb)][2]
                contrast_rows.append({"parser": parser, "model": m, "contrast": cname, "family": "W" if m in ("qwen", "gemma4") else "descriptive",
                                      "rate_a": store[(parser, m, ka)][0], "rate_b": store[(parser, m, kb)][0], "diff": d, "ci_lo": lo, "ci_hi": hi,
                                      "p_raw": pval(bs), "a_only_changed": int((ca & ~cb).sum()), "b_only_changed": int((cb & ~ca).sum()),
                                      "both_changed": int((ca & cb).sum())})
    for parser in ("strict", "last"):
        fam = [r for r in contrast_rows if r["parser"] == parser and r["family"] == "W"]
        if fam:
            for r, h in zip(fam, holm(np.array([r["p_raw"] for r in fam]))):
                r["p_holm"] = h; r["family_size"] = len(fam)

    def dump(name, rows):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(out / name, "w", newline="") as fh:
            wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(rows)
    dump("condition_coverage.csv", cond_rows); dump("transitions_3x3.csv", trans_rows); dump("comparisons.csv", cmp_rows)
    dump("repeat_identity.csv", ident_rows); dump("named_contrasts.csv", contrast_rows)
    json.dump({"draws": a.draws, "seed": SEED, "languages": langs, "pairs_per_language": [int(len(ix)) for ix in idx],
               "parser_recheck": {f"{k[0]}_{'agree' if k[1] else 'DISAGREE'}_with_stored": v for k, v in recheck.items()},
               "runs_complete": sorted(f"{m}/{n}" for m, n in runs)}, open(out / "summary.json", "w"), indent=1)
    print("G1_ANALYZE_OK", len(runs), "runs")


if __name__ == "__main__":
    main()
