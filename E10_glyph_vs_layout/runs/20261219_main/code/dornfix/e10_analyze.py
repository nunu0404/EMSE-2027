#!/usr/bin/env python3
"""E10 analysis, fixed in protocol.md before any judge call.

usage: e10_analyze.py [--raw DIR] [--out DIR] [--no-replication]
Prints E10_ANALYZE_OK at the end.
dornfix copy (2026-12-19): usage LABEL_DIR=<dir> e10_analyze.py ...; gold and the analysed pair set come from
$LABEL_DIR/rq2_pairs_3000_seed42.csv (pairs not in that file are dropped from every metric, flip and replication
comparison); pair counts come from that file.

Screens: original (package baseline images), mask (glyphs -> U+25A0), shuffle (glyphs permuted within line).
Per model x parser x screen x language and the equal-weight language mean:
  S = 1 - accepted/pairs, cond_acc = correct/accepted, E = correct/pairs, D = margin-direction agreement (ties 0.5),
  AA / BB counts, first-position rate.
Contrasts (S, E, D): mask - original, shuffle - original, mask - shuffle; Holm within model x parser x
  language-or-mean x metric (3 tests).
Against chance (0.5): D and cond_acc of each screen; Holm within model x parser x language-or-mean (6 tests).
Flips between screens (original-mask, original-shuffle, mask-shuffle): fixed-order flip rate, accepted in both but
  a different snippet, accepted under exactly one.
Intervals: snippet-cluster bootstrap (E2_E6/common/stats.py: B 10,000, seed 20261216; one weight matrix per
  language, shared by all screens, metrics and both models); equal-weight means average the language replicates.
Replication: original screen against the E7 baseline condition of the same model (Qwen2.5: 20261217_other_models;
  Gemma4: 20261217_main 24 GB and 20261217_other_models 48 GB).
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import stats as S  # noqa: E402

RUN = Path(__file__).resolve().parents[2]   # dornfix: copy lives in code/dornfix/
LABELS = Path(os.environ["LABEL_DIR"]) / "rq2_pairs_3000_seed42.csv"   # dornfix: no default
E7 = Path(_REPRO_ROOT + "/E7_rq2_fullgrid_gemma4/runs")
E7_BASE = "c07__monokai_dark__fs20__wrap80__lnon.jsonl"
SCREENS = ["original", "mask", "shuffle"]
FILES = {s: f"c{n}_{s}.jsonl" for n, s in enumerate(SCREENS)}
MODELS = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B"}
LANGS = ["java", "python", "cuda"]
RATIO = {"S": ("not_accepted", "one"), "cond_acc": ("correct", "accepted"), "E": ("correct", "one"), "D": ("d", "one")}
CONTRASTS = [("mask", "original"), ("shuffle", "original"), ("mask", "shuffle")]
CHANCE = ["D", "cond_acc"]
FLIPS = [("original", "mask"), ("original", "shuffle"), ("mask", "shuffle")]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gold() -> pd.Series:
    p = pd.read_csv(LABELS, usecols=["protocol_pair_id", "human_preference"])
    assert p.protocol_pair_id.is_unique
    return p.set_index("protocol_pair_id").human_preference


def n_label() -> dict:
    """language -> number of pairs in the label file (dornfix)"""
    return pd.read_csv(LABELS, usecols=["language"]).language.value_counts().to_dict()


def read_raw(path: Path) -> list:
    return [json.loads(x) for x in open(path)]


def frame(recs) -> pd.DataFrame:
    return pd.DataFrame([dict(condition=r["condition"], pair_id=r["pair_id"], language=r["language"], order=r["order"],
                              first=r["snippet_first"], second=r["snippet_second"], strict=r["strict_choice"],
                              lenient=r["lenient_choice"], margin=r["effective_margin"], raw_output=r["raw_output"],
                              argmax_ok=r.get("effective_argmax_matches_parsed"),
                              max_tokens=bool(r.get("reached_max_new_tokens"))) for r in recs])


def load_calls(raw: Path, key: str, log) -> pd.DataFrame:
    frozen = json.load(open(RUN / "calls/frozen.json"))
    parts, devices, visible, revisions, statuses = [], set(), set(), set(), set()
    for s in SCREENS:
        f = FILES[s]
        assert sha256(RUN / "calls" / f) == frozen["files"][f].get("package_sha256", frozen["files"][f]["sha256"]), f  # package copies: image paths relative to the package root
        man = json.load(open(raw / f"{key}__{f[:-6]}.manifest.json"))
        assert man["calls_sha256"] == frozen["files"][f]["sha256"], f
        for x in man["sessions"]:
            devices.add(x["environment"]["cuda_device_name"]); visible.add(x["environment"]["cuda_visible_devices"])
            revisions.add(x["model_revision"]); statuses.add(x["status"])
        recs = read_raw(raw / f"{key}__{f}")
        want = [json.loads(x)["call_id"] for x in open(RUN / "calls" / f)]
        got = [r["call_id"] for r in recs]
        assert len(got) == len(set(got)) == 6000 and set(got) == set(want), f
        parts.append(frame(recs))
    d = pd.concat(parts, ignore_index=True)
    log(f"  {key}: {len(d)} calls (3 screens x 6,000), ids equal to the frozen call files; devices {sorted(devices)}; "
        f"slices {sorted(visible)}; revisions {sorted(revisions)}; session status {sorted(statuses)}")
    assert len(devices) == 1 and len(revisions) == 1
    for s in SCREENS:
        q = d[d.condition == s]
        log(f"    {s}: strict parse failures {int(q.strict.isna().sum())}, lenient {int(q.lenient.isna().sum())}, "
            f"max_new_tokens reached {int(q.max_tokens.sum())}, missing margins {int(q.margin.isna().sum())}, "
            f"lenient verdict != effective argmax {int((q[q.lenient.notna()].argmax_ok == False).sum())}")  # noqa: E712
    return d


def to_pairs(d: pd.DataFrame, parser: str) -> pd.DataFrame:
    x = d.assign(sel=np.where(d[parser] == "A", d["first"], np.where(d[parser] == "B", d["second"], None)))
    ab, ba = x[x.order == "AB"], x[x.order == "BA"]
    m = ab.merge(ba, on=["condition", "pair_id", "language"], suffixes=("_ab", "_ba"), validate="one_to_one")
    assert (m.first_ab == m.second_ba).all() and (m.second_ab == m.first_ba).all()
    return pd.DataFrame(dict(condition=m.condition, pair_id=m.pair_id, language=m.language, snippet_i=m.first_ab,
                             snippet_j=m.second_ab, sel_ab=m.sel_ab, sel_ba=m.sel_ba, m_ab=m.margin_ab, m_ba=m.margin_ba,
                             raw_ab=m.raw_output_ab, raw_ba=m.raw_output_ba))


def pair_measures(p: pd.DataFrame, g: pd.Series) -> pd.DataFrame:
    p = p[p.pair_id.isin(g.index)]   # dornfix: analysed pair set = pairs of the label file
    gp = g.loc[p.pair_id].to_numpy()
    ok_ab = p.sel_ab.notna().to_numpy(); ok_ba = p.sel_ba.notna().to_numpy()
    both = ok_ab & ok_ba
    acc = both & (p.sel_ab.to_numpy() == p.sel_ba.to_numpy())
    c = ((p.m_ab - p.m_ba) / 2).fillna(0.0).to_numpy()
    gs = np.where(gp == p.snippet_i.to_numpy(), 1.0, -1.0)
    dsc = np.where(c == 0, 0.5, (np.sign(c) == gs).astype(float))
    return p.assign(parsed_both=both, accepted=acc, correct=acc & (p.sel_ab.to_numpy() == gp),
                    AA=both & (p.sel_ab == p.snippet_i).to_numpy() & (p.sel_ba == p.snippet_j).to_numpy(),
                    BB=both & (p.sel_ab == p.snippet_j).to_numpy() & (p.sel_ba == p.snippet_i).to_numpy(),
                    d=dsc, d_tie=(c == 0), not_accepted=~acc, one=1.0,
                    first_pos=((p.sel_ab == p.snippet_i).astype(float) + (p.sel_ba == p.snippet_j).astype(float)).to_numpy(),
                    invalid=(~ok_ab).astype(int) + (~ok_ba).astype(int))


def tables(P: pd.DataFrame) -> dict:
    """language -> {screen: pair table indexed by the 1,000 pair ids in a fixed order}"""
    out = {}
    nl = n_label()
    for lang in LANGS:
        L = P[P.language == lang]
        ids = sorted(L.pair_id.unique()); assert len(ids) == nl[lang]
        out[lang] = {c: q.set_index("pair_id").loc[ids] for c, q in L.groupby("condition")}
        assert sorted(out[lang]) == sorted(SCREENS)
        f = out[lang]["original"]
        assert all((q.snippet_i == f.snippet_i).all() for q in out[lang].values())
    return out


def weights(T: dict, clus: pd.Series) -> dict:
    return {lang: S.pair_weights(clus[T[lang]["original"].snippet_i].to_numpy(), clus[T[lang]["original"].snippet_j].to_numpy(),
                                 np.random.default_rng(S.SEED)) for lang in LANGS}


def ratio(W, num, den):
    n_, d_ = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        bt = (W @ n_) / (W @ d_)
    return (n_.sum() / d_.sum() if d_.sum() else np.nan), bt


def add_mean(boots, keys):
    for key in keys:
        pts = [boots[(lang, *key)][0] for lang in LANGS]
        bts = [boots[(lang, *key)][1] for lang in LANGS]
        boots[("equal_weight_mean", *key)] = (float(np.mean(pts)), np.mean(bts, axis=0))


def screen_metrics(name, parser, T, W, rows, boots):
    for lang in LANGS:
        for scr in SCREENS:
            q = T[lang][scr]
            r = dict(model=name, parser=parser, screen=scr, language=lang, n_pairs=len(q),
                     n_parsed_both=int(q.parsed_both.sum()), n_accepted=int(q.accepted.sum()), n_correct=int(q.correct.sum()),
                     n_AA=int(q.AA.sum()), n_BB=int(q.BB.sum()), n_D_ties=int(q.d_tie.sum()), invalid_calls=int(q.invalid.sum()),
                     first_position_rate=float(q.first_pos.sum() / (2 * len(q))))
            for k, (num, den) in RATIO.items():
                r[k], bt = ratio(W[lang], q[num], q[den])
                r[k + "_lo"], r[k + "_hi"] = S.ci(bt)
                boots[(lang, scr, k)] = (r[k], bt)
            rows.append(r)
    add_mean(boots, [(scr, k) for scr in SCREENS for k in RATIO])
    for scr in SCREENS:
        r = dict(model=name, parser=parser, screen=scr, language="equal_weight_mean")
        for k in RATIO:
            pt, bt = boots[("equal_weight_mean", scr, k)]
            r[k], (r[k + "_lo"], r[k + "_hi"]) = pt, S.ci(bt)
        rows.append(r)


def contrasts(name, parser, boots, out):
    for lang in LANGS + ["equal_weight_mean"]:
        for k in ["S", "E", "D"]:
            fam, ps = [], {}
            for a, b in CONTRASTS:
                pt = boots[(lang, a, k)][0] - boots[(lang, b, k)][0]
                bt = boots[(lang, a, k)][1] - boots[(lang, b, k)][1]
                ps[(a, b)] = S.boot_p(bt)
                lo, hi = S.ci(bt)
                fam.append(dict(model=name, parser=parser, language=lang, metric=k, contrast=f"{a} - {b}",
                                value_a=boots[(lang, a, k)][0], value_b=boots[(lang, b, k)][0],
                                delta_pp=100 * pt, lo_pp=100 * lo, hi_pp=100 * hi, bootstrap_p=ps[(a, b)], key=(a, b)))
            h = S.holm(ps)
            for x in fam:
                x["holm_p"] = h[x.pop("key")]
            out.extend(fam)


def chance(name, parser, boots, out):
    for lang in LANGS + ["equal_weight_mean"]:
        fam, ps = [], {}
        for scr in SCREENS:
            for k in CHANCE:
                pt, bt = boots[(lang, scr, k)]
                ps[(scr, k)] = S.boot_p(bt - 0.5)
                lo, hi = S.ci(bt)
                fam.append(dict(model=name, parser=parser, language=lang, screen=scr, metric=k, value=pt, lo=lo, hi=hi,
                                minus_half_pp=100 * (pt - 0.5), bootstrap_p=ps[(scr, k)], key=(scr, k)))
        h = S.holm(ps)
        for x in fam:
            x["holm_p"] = h[x.pop("key")]
        out.extend(fam)


def flips(name, parser, T, W, out):
    boots = {}
    for lang in LANGS:
        sel = {s: (T[lang][s].sel_ab.to_numpy(dtype=object), T[lang][s].sel_ba.to_numpy(dtype=object)) for s in SCREENS}
        n = len(T[lang]["original"])   # dornfix
        ok = lambda v: np.array([isinstance(x, str) for x in v])  # noqa: E731
        for a, b in FLIPS:
            fn = np.zeros(n); fd = np.zeros(n)
            for o in (0, 1):
                both = ok(sel[a][o]) & ok(sel[b][o])
                fd += both; fn += both & (sel[a][o] != sel[b][o])
            va = ok(sel[a][0]) & ok(sel[a][1]) & (sel[a][0] == sel[a][1])
            vb = ok(sel[b][0]) & ok(sel[b][1]) & (sel[b][0] == sel[b][1])
            cd = (va & vb).astype(float); cn = (va & vb & (sel[a][0] != sel[b][0])).astype(float)
            tn = (va ^ vb).astype(float)
            for meas, num, den in (("fixed_order_flip", fn, fd), ("accepted_in_both_but_different_snippet", cn, cd),
                                   ("accepted_under_exactly_one", tn, np.ones(n))):
                pt, bt = ratio(W[lang], num, den)
                lo, hi = S.ci(bt)
                out.append(dict(model=name, parser=parser, language=lang, screens=f"{a} vs {b}", measure=meas,
                                value_pct=100 * pt, lo=100 * lo, hi=100 * hi, numerator=int(num.sum()), denominator=int(den.sum())))
                boots[(lang, (a, b), meas)] = (pt, bt)
    for (a, b) in FLIPS:
        for meas in ("fixed_order_flip", "accepted_in_both_but_different_snippet", "accepted_under_exactly_one"):
            pt = np.mean([boots[(lang, (a, b), meas)][0] for lang in LANGS])
            bt = np.mean([boots[(lang, (a, b), meas)][1] for lang in LANGS], axis=0)
            lo, hi = S.ci(bt)
            out.append(dict(model=name, parser=parser, language="equal_weight_mean", screens=f"{a} vs {b}", measure=meas,
                            value_pct=100 * pt, lo=100 * lo, hi=100 * hi, numerator="", denominator=""))


def replication(key, name, d, g, out, log):
    refs = {"qwen": [("E7 Qwen2.5 run, 2g.48gb (20261217_other_models)", E7 / "20261217_other_models/raw_qwen")],
            "gemma4": [("E7 Gemma4 run, 1g.24gb (20261217_main)", E7 / "20261217_main/raw"),
                       ("E7 Gemma4 run, 2g.48gb (20261217_other_models)", E7 / "20261217_other_models/raw_gemma4")]}[key]
    new = d[d.condition == "original"]
    for ref_name, folder in refs:
        ref = frame(read_raw(folder / f"{key}__{E7_BASE}"))
        assert len(ref) == 6000
        m = new.merge(ref, on=["pair_id", "order"], suffixes=("", "_ref"), validate="one_to_one")
        assert len(m) == 6000 and (m["first"] == m.first_ref).all()
        log(f"  {name} original screen vs {ref_name}: identical raw output in {int((m.raw_output == m.raw_output_ref).sum())} of 6000 calls")
        for parser in ("strict", "lenient"):
            pn = pair_measures(to_pairs(new, parser), g)
            pr = pair_measures(to_pairs(ref.assign(condition="original"), parser), g)
            j = pn.merge(pr, on=["pair_id", "language"], suffixes=("", "_ref"), validate="one_to_one")
            na = lambda s: s.fillna("<none>")  # noqa: E731
            for lang, q in j.groupby("language"):
                same = int((na(q.sel_ab) == na(q.sel_ab_ref)).sum() + (na(q.sel_ba) == na(q.sel_ba_ref)).sum())
                out.append(dict(model=name, reference=ref_name, parser=parser, language=lang, presentations=2 * len(q),
                                same_chosen_snippet=same, same_share=same / (2 * len(q)),
                                S_new=q.not_accepted.mean(), S_ref=q.not_accepted_ref.mean(),
                                E_new=q.correct.mean(), E_ref=q.correct_ref.mean(), D_new=q.d.mean(), D_ref=q.d_ref.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RUN / "raw")
    ap.add_argument("--out", type=Path, default=RUN / "analysis")
    ap.add_argument("--no-replication", action="store_true")
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m, flush=True); lines.append(str(m))
    g = gold(); clus = S.snippet_clusters()
    rows, crow, hrow, frow, rep = [], [], [], [], []
    log(f"E10 analysis {datetime.now(timezone.utc).isoformat()} raw {args.raw}")
    for key, name in MODELS.items():
        log(f"== {name} ({key})")
        d = load_calls(args.raw, key, log)
        for parser in ("strict", "lenient"):
            P = pair_measures(to_pairs(d, parser), g)
            assert len(P) == 3 * len(g)
            T = tables(P); W = weights(T, clus); boots = {}
            screen_metrics(name, parser, T, W, rows, boots)
            contrasts(name, parser, boots, crow)
            chance(name, parser, boots, hrow)
            flips(name, parser, T, W, frow)
        if not args.no_replication:
            replication(key, name, d, g, rep, log)
    R, C, H, F, X = (pd.DataFrame(x) for x in (rows, crow, hrow, frow, rep))
    R.to_csv(args.out / "screen_metrics.csv", index=False)
    C.to_csv(args.out / "contrasts.csv", index=False)
    H.to_csv(args.out / "against_chance.csv", index=False)
    F.to_csv(args.out / "flips.csv", index=False)
    if len(X):
        X.to_csv(args.out / "replication_original_vs_e7.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    for (mname, parser), q in R[R.language == "equal_weight_mean"].groupby(["model", "parser"], sort=False):
        log(f"\n-- {mname} {parser}: equal-weight language mean (%)")
        log((q.set_index("screen")[["S", "cond_acc", "E", "D"]] * 100).round(1).to_string())
    c = C[C.language == "equal_weight_mean"]
    log("\n-- contrasts, equal-weight mean (pp)")
    log(c[["model", "parser", "metric", "contrast", "delta_pp", "lo_pp", "hi_pp", "holm_p"]].round(4).to_string(index=False))
    f = F[(F.language == "equal_weight_mean")]
    log("\n-- flips between screens, equal-weight mean (%)")
    log(f[["model", "parser", "screens", "measure", "value_pct", "lo", "hi"]].round(2).to_string(index=False))
    (args.out / "validation.log").write_text("\n".join(lines) + "\nE10_ANALYZE_OK\n")
    print("E10_ANALYZE_OK")


if __name__ == "__main__":
    main()
