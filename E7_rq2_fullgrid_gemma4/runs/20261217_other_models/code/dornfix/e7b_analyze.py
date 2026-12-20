#!/usr/bin/env python3
"""E7b five-model RQ2 grid: validation, per-condition metrics, change against the baseline rendering and
replication checks (protocol Addendum 2).
usage: LABEL_DIR=<dir> e7b_analyze.py --out DIR --models qwen gemma4 [internvl3_5 gemma qwen3]
Prints E7B_ANALYZE_OK at the end.
dornfix copy (2026-12-19): gold and the analysed pair set come from $LABEL_DIR/rq2_pairs_3000_seed42.csv (pairs not
in that file are dropped from every metric, including the replication checks); pair counts come from that file."""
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

RUNS = Path(_REPRO_ROOT + "/E7_rq2_fullgrid_gemma4/runs")
RUN = RUNS / "20261217_other_models"
CALLS = RUNS / "20261217_main/calls"
RQ2 = S.PKG / "results/rq2_reliability"
BASE = "monokai_dark__fs20__wrap80__lnon"
LANGS = ["java", "python", "cuda"]
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B",
         "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
RATIO = {"S": ("not_accepted", "one"), "cond_acc": ("correct", "accepted"), "E": ("correct", "one"), "D": ("d", "one")}
DELTA_METRICS = ["S", "E", "D"]
# Qwen3-VL ran on the two 24 GB container slices (protocol Addendum 3); every other model in raw_<model>/ here.
RAW = {"qwen3": RUNS / "20261219_qwen3_24gb/raw"}
LABELS = Path(os.environ["LABEL_DIR"]) / "rq2_pairs_3000_seed42.csv"   # dornfix: no default


def raw_dir(key: str) -> Path:
    return RAW.get(key, RUN / f"raw_{key}")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def gold() -> pd.Series:
    p = pd.read_csv(LABELS, usecols=["protocol_pair_id", "language", "human_preference"])
    assert p.protocol_pair_id.is_unique
    return p.set_index("protocol_pair_id").human_preference


def n_label() -> dict:
    """language -> number of pairs in the label file (dornfix)"""
    return pd.read_csv(LABELS, usecols=["language"]).language.value_counts().to_dict()


def queue():
    return [x.strip() for x in open(CALLS / "queue.txt") if x.strip()]


def load_calls(raw_dir: Path, key: str, log, check: bool) -> pd.DataFrame:
    """All 17 condition files of one model run -> one row per call."""
    frozen = json.load(open(CALLS / "frozen.json"))
    rows, devices, revisions, statuses = [], set(), set(), set()
    for f in queue():
        stem = f[: -len(".jsonl")]
        recs = [json.loads(x) for x in open(raw_dir / f"{key}__{f}")]
        if check:
            assert sha256(CALLS / f) == frozen["files"][f]["sha256"], f
            man = json.load(open(raw_dir / f"{key}__{stem}.manifest.json"))
            assert man["calls_sha256"] == frozen["files"][f]["sha256"], f
            for s in man["sessions"]:
                devices.add(s["environment"]["cuda_device_name"]); revisions.add(s["model_revision"]); statuses.add(s["status"])
            want = [json.loads(x)["call_id"] for x in open(CALLS / f)]
            got = [r["call_id"] for r in recs]
            assert len(got) == len(set(got)) == 6000 and set(got) == set(want), f
        for r in recs:
            rows.append(dict(condition=r["condition"], pair_id=r["pair_id"], language=r["language"], order=r["order"],
                             first=r["snippet_first"], second=r["snippet_second"], strict=r["strict_choice"],
                             lenient=r["lenient_choice"], margin=r["effective_margin"], raw_output=r["raw_output"],
                             argmax_ok=r.get("effective_argmax_matches_parsed")))
    d = pd.DataFrame(rows)
    if check:
        log(f"  {raw_dir.name}: {len(d)} calls, 17 conditions x 6,000, ids equal to the frozen call files; "
            f"devices {sorted(devices)}; revisions {sorted(revisions)}; session status {sorted(statuses)}")
        assert len(devices) == 1 and len(revisions) == 1
        for p in ("strict", "lenient"):
            log(f"  {p} parse failures: {int(d[p].isna().sum())} of {len(d)}")
        parsed = d[d.lenient.notna()]
        log(f"  lenient verdict differs from effective verdict-token argmax: {int((parsed.argmax_ok == False).sum())}; "  # noqa: E712
            f"missing margins: {int(d.margin.isna().sum())}")
    return d


def to_pairs(d: pd.DataFrame, parser: str) -> pd.DataFrame:
    """calls (one per order) -> one row per condition x pair with the chosen snippet per order and margins."""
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


def metrics(name, parser, P, clus, rows, drows):
    boots = {}
    nl = n_label()
    for lang in LANGS:
        L = P[P.language == lang]
        ids = sorted(L.pair_id.unique()); assert len(ids) == nl[lang]
        t = {c: q.set_index("pair_id").loc[ids] for c, q in L.groupby("condition")}
        assert len(t) == 17
        f = t[BASE]
        W = S.pair_weights(clus[f.snippet_i].to_numpy(), clus[f.snippet_j].to_numpy(), np.random.default_rng(S.SEED))
        for cnd, q in t.items():
            assert (q.snippet_i == f.snippet_i).all()
            r = dict(model=name, parser=parser, condition=cnd, language=lang, n_pairs=len(ids),
                     n_parsed_both=int(q.parsed_both.sum()), n_accepted=int(q.accepted.sum()), n_correct=int(q.correct.sum()),
                     n_AA=int(q.AA.sum()), n_BB=int(q.BB.sum()), n_D_ties=int(q.d_tie.sum()), invalid_calls=int(q.invalid.sum()),
                     first_position_rate=float(q.first_pos.sum() / (2 * len(ids))))
            for k, (num, den) in RATIO.items():
                n_, d_ = q[num].to_numpy(dtype=float), q[den].to_numpy(dtype=float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    bt = (W @ n_) / (W @ d_)
                r[k] = n_.sum() / d_.sum() if d_.sum() else np.nan
                r[k + "_lo"], r[k + "_hi"] = S.ci(bt)
                boots[(lang, cnd, k)] = (r[k], bt)
            rows.append(r)
    for cnd in sorted({k[1] for k in boots}):
        r = dict(model=name, parser=parser, condition=cnd, language="equal_weight_mean")
        for k in RATIO:
            pt = np.mean([boots[(l, cnd, k)][0] for l in LANGS]); bt = np.mean([boots[(l, cnd, k)][1] for l in LANGS], axis=0)
            r[k], (r[k + "_lo"], r[k + "_hi"]) = pt, S.ci(bt)
            boots[("equal_weight_mean", cnd, k)] = (pt, bt)
        rows.append(r)
    for lang in LANGS + ["equal_weight_mean"]:
        for k in DELTA_METRICS:
            ps, fam = {}, []
            for cnd in sorted({c for (l, c, kk) in boots if l == lang and kk == k}):
                if cnd == BASE:
                    continue
                pt = boots[(lang, cnd, k)][0] - boots[(lang, BASE, k)][0]
                bt = boots[(lang, cnd, k)][1] - boots[(lang, BASE, k)][1]
                ps[cnd] = S.boot_p(bt)
                fam.append(dict(model=name, parser=parser, language=lang, metric=k, condition=cnd, baseline=BASE,
                                value=boots[(lang, cnd, k)][0], baseline_value=boots[(lang, BASE, k)][0],
                                delta_pp=100 * pt, lo_pp=100 * S.ci(bt)[0], hi_pp=100 * S.ci(bt)[1], bootstrap_p=ps[cnd]))
            assert len(fam) == 16
            h = S.holm(ps)
            for x in fam:
                x["holm_p"] = h[x["condition"]]
            drows.extend(fam)


def simple(P: pd.DataFrame) -> pd.DataFrame:
    """point S/E/D per condition x language (no intervals), for replication checks."""
    return P.groupby(["condition", "language"]).agg(S=("not_accepted", "mean"), E=("correct", "mean"), D=("d", "mean"),
                                                   invalid=("invalid", "sum")).reset_index()


def compare(name, ref_name, parser, new: pd.DataFrame, ref: pd.DataFrame, out):
    k = ["condition", "pair_id", "language"]
    m = new.merge(ref, on=k, suffixes=("", "_ref"), validate="one_to_one")
    assert (m.snippet_i == m.snippet_i_ref).all()
    na = lambda s: s.fillna("<none>")  # noqa: E731
    same_ab = na(m.sel_ab) == na(m.sel_ab_ref); same_ba = na(m.sel_ba) == na(m.sel_ba_ref)
    m = m.assign(same=same_ab.astype(int) + same_ba.astype(int))
    sn, sr = simple(new[new.condition.isin(m.condition.unique())]), simple(ref)
    s = sn.merge(sr, on=["condition", "language"], suffixes=("", "_ref"))
    for (cnd, lang), q in m.groupby(["condition", "language"]):
        z = s[(s.condition == cnd) & (s.language == lang)].iloc[0]
        out.append(dict(model=name, reference=ref_name, parser_new=parser, condition=cnd, language=lang,
                        presentations=2 * len(q), same_chosen_snippet=int(q.same.sum()),
                        same_share=q.same.sum() / (2 * len(q)), invalid_new=int(z.invalid), invalid_ref=int(z.invalid_ref),
                        S_new=z.S, S_ref=z.S_ref, dS_pp=100 * (z.S - z.S_ref), E_new=z.E, E_ref=z.E_ref,
                        dE_pp=100 * (z.E - z.E_ref), D_new=z.D, D_ref=z.D_ref, dD_pp=100 * (z.D - z.D_ref)))


def archive_qwen(g) -> pd.DataFrame:
    a = pd.read_csv(RQ2 / "full_grid_2models/A_B_PAIR_LEVEL.csv",
                    usecols=["experiment", "condition", "model", "language", "pair_id", "snippet_i", "snippet_j",
                             "selected_ab", "selected_ba", "margin_ab", "margin_ba"])
    a = a[(a.model == "Qwen/Qwen2.5-VL-7B-Instruct") & ~((a.experiment == "perturbation") & (a.condition == "baseline"))]
    assert len(a) == 17 * 3000 and not a.duplicated(["condition", "pair_id"]).any()
    p = pd.DataFrame(dict(condition=a.condition, pair_id=a.pair_id, language=a.language, snippet_i=a.snippet_i,
                          snippet_j=a.snippet_j, sel_ab=a.selected_ab.where(a.selected_ab.notna(), None),
                          sel_ba=a.selected_ba.where(a.selected_ba.notna(), None), m_ab=a.margin_ab, m_ba=a.margin_ba))
    return pair_measures(p.reset_index(drop=True), g)


def archive_gemma4(g) -> pd.DataFrame:
    files = [RQ2 / "reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl",
             RQ2 / "reduced_grid_extensions/blur12_extension/raw_calls/gemma4_blur12_raw.jsonl",
             RQ2 / "reduced_grid_extensions/friendly_extension/raw_calls/gemma4_friendly_raw.jsonl"]
    rows = []
    for f in files:
        for x in open(f):
            r = json.loads(x)
            rows.append(dict(condition=r["condition"], pair_id=r["pair_id"], language=r["language"], order=r["order"],
                             first=r["snippet_first"], second=r["snippet_second"], strict=None, lenient=r["parsed_choice"],
                             margin=r["margin"], raw_output=r["raw_output"], argmax_ok=None))
    d = pd.DataFrame(rows)
    assert len(d) == 60000 and not d.duplicated(["condition", "pair_id", "order"]).any()
    return pair_measures(to_pairs(d, "lenient"), g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m, flush=True); lines.append(str(m))
    g = gold(); clus = S.snippet_clusters()
    rows, drows, rep = [], [], []
    log(f"E7b analysis {datetime.now(timezone.utc).isoformat()} models {args.models}")
    calls = {}
    for key in args.models:
        log(f"== {NAMES[key]} ({key})")
        calls[key] = load_calls(raw_dir(key), key, log, check=True)
        for parser in ("strict", "lenient"):
            P = pair_measures(to_pairs(calls[key], parser), g)
            assert len(P) == 17 * len(g)
            metrics(NAMES[key], parser, P, clus, rows, drows)
    log("== replication checks")
    if "qwen" in calls:
        ref = archive_qwen(g)
        for parser in ("lenient", "strict"):
            compare(NAMES["qwen"], "archived full grid (package)", parser, pair_measures(to_pairs(calls["qwen"], parser), g), ref, rep)
    if "gemma4" in calls:
        c24 = load_calls(RUNS / "20261217_main/raw", "gemma4", log, check=True)
        arch = archive_gemma4(g)
        for parser in ("lenient", "strict"):
            new = pair_measures(to_pairs(calls["gemma4"], parser), g)
            compare(NAMES["gemma4"], "24 GB container run (20261217_main)", parser, new, pair_measures(to_pairs(c24, parser), g), rep)
            compare(NAMES["gemma4"], "archived reduced grid + extensions (package)", parser, new, arch, rep)
        raw_same = calls["gemma4"].merge(c24, on=["condition", "pair_id", "order"], suffixes=("", "_24"))
        log(f"  Gemma4 48 GB vs 24 GB: identical raw output in {int((raw_same.raw_output == raw_same.raw_output_24).sum())} "
            f"of {len(raw_same)} calls")
    R, D, X = pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(rep)
    R.to_csv(args.out / "condition_metrics.csv", index=False)
    D.to_csv(args.out / "delta_vs_baseline.csv", index=False)
    X.to_csv(args.out / "replication_checks.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    for (mname, parser), q in R[R.language == "equal_weight_mean"].groupby(["model", "parser"], sort=False):
        log(f"\n-- {mname} {parser}: equal-weight language mean (%)")
        log((q.set_index("condition")[["S", "cond_acc", "E", "D"]] * 100).round(1).to_string())
    if len(X):
        log("\n-- replication: share of presentations with the same chosen snippet, pooled over languages")
        y = X.groupby(["model", "reference", "parser_new", "condition"]).agg(same=("same_chosen_snippet", "sum"), n=("presentations", "sum"))
        y["share_pct"] = (100 * y.same / y.n).round(1)
        log(y.reset_index().pivot_table(index=["model", "reference", "parser_new"], values="share_pct",
                                        aggfunc=["min", "median", "max"]).to_string())
    (args.out / "validation.log").write_text("\n".join(lines) + "\nE7B_ANALYZE_OK\n")
    print("E7B_ANALYZE_OK")


if __name__ == "__main__":
    main()
