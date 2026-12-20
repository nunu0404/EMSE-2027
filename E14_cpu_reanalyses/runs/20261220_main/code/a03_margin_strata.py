#!/usr/bin/env python3
"""E14 A03: margin stratification of display reversals and fixed-order flips (five-judge E7 grid, 2,938 pairs).

Definitions (source: E7 e7_flips.py / e7b_analyze.py, corrected-label pair set):
  c       order-averaged effective verdict-token margin (m_AB - m_BA)/2 of a pair at the baseline rendering
          (monokai dark, 20 px, wrap 80); |c| is the baseline confidence. Parser-independent.
  reversal  pair accepted (same snippet in both orders) under the baseline AND under the other condition, with a
          different chosen snippet (= e7_flips 'accepted_in_both_but_different_snippet'); rate denominator: jointly
          accepted pairs.
  flip    fixed-order flip: same (pair, order) presentation parsed under both conditions with a different chosen
          snippet (= e7_flips 'fixed_order_flip'); denominator: presentations parsed under both.
  strata  primary: terciles of baseline |c| over all 2,938 analysed pairs, one set of cut points per model, pooled
          over languages, value-based (pd.qcut on the values; tied margins stay in one stratum). The strata are the
          same for every contrast, reversals and flips. Secondary: quartiles (same rule); terciles of baseline |c|
          among the jointly accepted pairs of each contrast ('joint' strata, the definition behind the protocol's
          verified counts).
  contrasts  the 16 conditions against the baseline rendering.
  intervals  pooled ratio sum(num)/sum(den) over languages; 95% percentile interval from the source's snippet-
          cluster bootstrap (per-language weight matrices, seed 20261216, B 10,000, as e7b_analyze.metrics());
          strata are fixed at their sample values.
  screening  keep a pair if its baseline |c| >= the (100-k)th percentile of baseline |c| (k = 50, 75; ties kept);
          report the share of reversals (and flips) outside the kept set. Secondary 'both displays': each display
          keeps its own top k% and a reversal survives only if the pair is kept under both.
  rubric comparison  rubric-irrelevant = {friendly/20/80, mono/20/80 (theme), monokai/24/80 (type size)};
          rubric-named = {monokai/20/60 (wrap), no indentation, no blank lines}; pooled rate over the contrasts of a
          group per stratum; difference named - irrelevant, bootstrap p (stats.boot_p), Holm over the five judges
          within (parser, measure, stratum). Primary: lenient, reversals, high tercile.
Parsers: lenient (primary, as the source flip tables) and strict alongside, in separate files.
Outputs: analysis/A03/*.csv, validation.log. Prints E14_A03_OK."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a01_common as C  # noqa: E402

S = C.S
OUT = C.RUN / "analysis/A03"
SRC = C.E7 / "analysis_dornfix"
T3 = ["low", "mid", "high"]
T4 = ["q1", "q2", "q3", "q4"]
F = C.F
IRRELEVANT = [F.cond("friendly_light", 20, 80), F.cond("mono_light", 20, 80), F.cond("monokai_dark", 24, 80)]
NAMED = [F.cond("monokai_dark", 20, 60), "no_indent", "no_blank_lines"]


def strata(absc: np.ndarray, k: int, labels) -> np.ndarray:
    s, edges = pd.qcut(absc, k, labels=labels, retbins=True)
    assert len(np.unique(edges)) == k + 1, f"duplicate {k}-tile edges {edges}"
    return np.asarray(s.astype(str))


def contrast_vectors(b: pd.DataFrame, q: pd.DataFrame):
    """per-pair reversal / joint-accepted indicators and per-pair flip numerator / denominator (0-2)"""
    joint = (b.accepted & q.accepted).to_numpy()
    rev = joint & (b.sel_ab.to_numpy() != q.sel_ab.to_numpy())
    fn = np.zeros(len(b)); fd = np.zeros(len(b))
    for col in ("sel_ab", "sel_ba"):
        x, y = b[col].to_numpy(dtype=object), q[col].to_numpy(dtype=object)
        ok = np.array([isinstance(v, str) for v in x]) & np.array([isinstance(v, str) for v in y])
        fd += ok; fn += ok & (x != y)
    return rev.astype(float), joint.astype(float), fn, fd


def anchor_reproduction(key: str, log) -> list:
    """protocol's verified counts: 3,000 presented pairs, recorded 'margin' field (= pre-softcap logits for Gemma4),
    lenient parser, terciles among the jointly accepted pairs. Minimal reader (three conditions only) feeding the
    source to_pairs(); used for this check only."""
    want = [C.BASE, F.cond("monokai_dark", 20, 60), F.cond("friendly_light", 20, 80)]
    rows = []
    for c in want:
        f = next(C.E.raw_dir(key).glob(f"{key}__c*__{c}.jsonl"))
        for x in open(f):
            r = json.loads(x)
            rows.append(dict(condition=r["condition"], pair_id=r["pair_id"], language=r["language"], order=r["order"],
                             first=r["snippet_first"], second=r["snippet_second"], lenient=r["lenient_choice"],
                             margin=r["margin"], raw_output=r["raw_output"]))
    p = C.E.to_pairs(pd.DataFrame(rows), "lenient")
    p = p.assign(acc=p.sel_ab.notna() & (p.sel_ab == p.sel_ba), c=((p.m_ab - p.m_ba) / 2).fillna(0.0))
    t = {c: q.set_index("pair_id").sort_index() for c, q in p.groupby("condition")}
    b = t[C.BASE]; assert len(b) == 3000
    out = []
    for c in want[1:]:
        q = t[c].loc[b.index]
        joint = (b.acc & q.acc).to_numpy(); rev = joint & (b.sel_ab != q.sel_ab).to_numpy()
        a = b.c.abs().to_numpy()[joint]; r = rev[joint]
        rules = {"value_cut_ties_down": pd.qcut(a, 3, labels=False),
                 "value_cut_ties_up": np.digitize(a, np.percentile(a, [100 / 3, 200 / 3]), right=False),
                 "rank_first": pd.qcut(pd.Series(a).rank(method="first"), 3, labels=False).to_numpy()}
        for rule, s in rules.items():
            out.append(dict(model=C.NAMES[key], contrast=C.short(c), rule=rule, n_pairs=3000, margin_field="margin",
                            reversals=int(r.sum()), **{f"rev_{T3[i]}": int(r[s == i].sum()) for i in range(3)}))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m, flush=True); lines.append(str(m))
    log(f"E14 A03 {datetime.now(timezone.utc).isoformat()}; source {C.E7}; labels {C.os.environ['LABEL_DIR']}; "
        f"bootstrap seed {S.SEED}, B {S.B}")
    g = C.E.gold(); clus = S.snippet_clusters()
    flips_src = {p: pd.read_csv(SRC / f"flips_{p}/flips_by_group.csv") for p in ("lenient", "strict")}
    R = {p: [] for p in ("lenient", "strict")}          # primary tercile strata
    Q = {p: [] for p in ("lenient", "strict")}          # quartile strata
    J = {p: [] for p in ("lenient", "strict")}          # joint-accepted tercile strata
    K = {p: [] for p in ("lenient", "strict")}          # screening
    RB = {p: [] for p in ("lenient", "strict")}         # rubric comparison (before Holm)
    CUTS, ANCH = [], []

    def ci_row(lw, num, den):
        bt = C.boot_ratio(lw, num, den); lo, hi = S.ci(bt)
        return (num.sum() / den.sum() if den.sum() else np.nan), lo, hi

    for key in C.MODELS:
        name = C.NAMES[key]
        log(f"== {name} ({key})")
        calls = C.load_model(key, log, check=False)
        absc_ref = None
        for parser in ("lenient", "strict"):
            t = C.by_condition(C.pairs(calls, parser, g))
            b = t[C.BASE]
            absc = np.abs(b.c.to_numpy())
            if absc_ref is None:
                absc_ref = absc
                lw = C.lang_weights(b, clus)
            assert np.array_equal(absc, absc_ref)
            s3 = strata(absc, 3, T3); s4 = strata(absc, 4, T4)
            if parser == "lenient":
                e3 = np.quantile(absc, [1 / 3, 2 / 3]); e4 = np.quantile(absc, [.25, .5, .75])
                CUTS.append(dict(model=name, n_pairs=len(absc), tercile_cut_1=e3[0], tercile_cut_2=e3[1],
                                 **{f"n_{x}": int((s3 == x).sum()) for x in T3},
                                 quartile_cuts=";".join(f"{v:g}" for v in e4), **{f"n_{x}": int((s4 == x).sum()) for x in T4},
                                 share_c_zero=float((absc == 0).mean()), unique_abs_c=int(len(np.unique(absc)))))
            lang = b.language.to_numpy()
            vec = {}
            for cnd in C.ANCHORED:
                q = t[cnd]
                assert (q.index == b.index).all()
                rev, joint, fn, fd = contrast_vectors(b, q)
                vec[cnd] = (rev, joint, fn, fd)
                kind = C.anchored_kind(cnd); base = dict(model=name, parser=parser, contrast=C.short(cnd), condition=cnd,
                                                          kind=kind, rubric=C.rubric(kind.split(" ")[0]))
                # source cross-check (e7_flips single-contrast groups)
                grp = {F.cond("monokai_dark", 24, 80): "font_size_anchored", F.cond("monokai_dark", 20, 60): "wrap_width_anchored",
                       **{p_: p_ for p_ in F.PERT}}.get(cnd)
                if grp:
                    fs = flips_src[parser]
                    for l in C.LANGS:
                        m = lang == l
                        for meas, num, den in (("fixed_order_flip", fn, fd), ("accepted_in_both_but_different_snippet", rev, joint)):
                            z = fs[(fs.model == name) & (fs.language == l) & (fs.group == grp) & (fs.measure == meas)].iloc[0]
                            assert int(z.denominator) == int(den[m].sum()) and abs(z.value_pct - 100 * num[m].sum() / den[m].sum()) < 1e-9, (name, cnd, l, meas)
                for strat_name, sv, labels, store in (("tercile", s3, T3, R), ("quartile", s4, T4, Q)):
                    for st in labels + ["all"]:
                        ms = np.ones(len(b), bool) if st == "all" else (sv == st)
                        row = dict(base, stratum=st, n_pairs=int(ms.sum()))
                        for meas, num, den in (("reversals", rev, joint), ("flips", fn, fd)):
                            nm, dn = num * ms, den * ms
                            pt, lo, hi = ci_row(lw, nm, dn)
                            row[meas] = int(nm.sum()); row[f"{meas}_den"] = int(dn.sum())
                            row[f"{meas}_rate_pct"] = 100 * pt; row[f"{meas}_lo"] = 100 * lo; row[f"{meas}_hi"] = 100 * hi
                        for l in C.LANGS:
                            row[f"reversals_{l}"] = int((rev * ms)[lang == l].sum()); row[f"flips_{l}"] = int((fn * ms)[lang == l].sum())
                        store[parser].append(row)
                # joint-accepted strata (anchor definition, on the analysed pairs and effective margins)
                jm = joint.astype(bool)
                sj = np.full(len(b), "", dtype=object); sj[jm] = strata(absc[jm], 3, T3)
                for st in T3:
                    ms = sj == st
                    pt, lo, hi = ci_row(lw, rev * ms, joint * ms)
                    J[parser].append(dict(base, stratum=st, joint_accepted=int(ms.sum()), reversals=int((rev * ms).sum()),
                                          rate_pct=100 * pt, lo=100 * lo, hi=100 * hi,
                                          abs_c_range=f"{absc[ms].min():g}-{absc[ms].max():g}"))
                # screening by baseline |c|
                qc = np.abs(q.c.to_numpy())
                for k in (50, 75):
                    keep = absc >= np.quantile(absc, 1 - k / 100)
                    keep_q = qc >= np.quantile(qc, 1 - k / 100)
                    row = dict(base, keep_top_pct=k, kept_pairs=int(keep.sum()), kept_share_pct=100 * keep.mean(),
                               reversals=int(rev.sum()), reversals_removed=int((rev * ~keep).sum()))
                    pt, lo, hi = ci_row(lw, rev * ~keep, rev)
                    row.update(reversals_removed_pct=100 * pt, lo=100 * lo, hi=100 * hi,
                               joint_accepted=int(joint.sum()), joint_accepted_removed=int((joint * ~keep).sum()),
                               joint_accepted_removed_pct=100 * (joint * ~keep).sum() / joint.sum(),
                               reversal_rate_all_pct=100 * rev.sum() / joint.sum(),
                               reversal_rate_kept_pct=100 * (rev * keep).sum() / (joint * keep).sum(),
                               flips=int(fn.sum()), flips_removed=int((fn * ~keep).sum()),
                               flips_removed_pct=100 * (fn * ~keep).sum() / fn.sum() if fn.sum() else np.nan,
                               both_displays_kept_pairs=int((keep & keep_q).sum()),
                               both_displays_reversals_removed=int((rev * ~(keep & keep_q)).sum()),
                               both_displays_reversals_removed_pct=100 * (rev * ~(keep & keep_q)).sum() / rev.sum() if rev.sum() else np.nan,
                               both_displays_joint_accepted_removed_pct=100 * (joint * ~(keep & keep_q)).sum() / joint.sum())
                    K[parser].append(row)
            # rubric-named vs rubric-irrelevant, pooled over the contrasts of each group, per stratum
            for meas, ix in (("reversals", (0, 1)), ("flips", (2, 3))):
                for st in T3 + ["all"]:
                    ms = np.ones(len(b), bool) if st == "all" else (s3 == st)
                    res = {}
                    for gname, conds in (("named", NAMED), ("irrelevant", IRRELEVANT)):
                        num = sum(vec[c][ix[0]] for c in conds) * ms; den = sum(vec[c][ix[1]] for c in conds) * ms
                        res[gname] = (num.sum() / den.sum() if den.sum() else np.nan, C.boot_ratio(lw, num, den), int(num.sum()), int(den.sum()))
                    d = res["named"][1] - res["irrelevant"][1]
                    RB[parser].append(dict(model=name, parser=parser, measure=meas, stratum=st,
                                           named_count=res["named"][2], named_den=res["named"][3], named_rate_pct=100 * res["named"][0],
                                           irrelevant_count=res["irrelevant"][2], irrelevant_den=res["irrelevant"][3],
                                           irrelevant_rate_pct=100 * res["irrelevant"][0],
                                           diff_pp=100 * (res["named"][0] - res["irrelevant"][0]),
                                           lo_pp=100 * S.ci(d)[0], hi_pp=100 * S.ci(d)[1], bootstrap_p=S.boot_p(d)))
            log(f"  {parser}: 16 contrasts done; flip/reversal totals match analysis_dornfix/flips_{parser} single-contrast groups")
        del calls
        ANCH.extend(anchor_reproduction(key, log))

    for parser in ("lenient", "strict"):
        pd.DataFrame(R[parser]).to_csv(OUT / f"strata_tercile_{parser}.csv", index=False)
        pd.DataFrame(Q[parser]).to_csv(OUT / f"strata_quartile_{parser}.csv", index=False)
        pd.DataFrame(J[parser]).to_csv(OUT / f"strata_joint_tercile_{parser}.csv", index=False)
        pd.DataFrame(K[parser]).to_csv(OUT / f"screening_{parser}.csv", index=False)
        rb = pd.DataFrame(RB[parser])
        rb["holm_p"] = np.nan
        for (meas, st), x in rb.groupby(["measure", "stratum"]):
            h = S.holm(dict(zip(x.model, x.bootstrap_p)))
            rb.loc[x.index, "holm_p"] = x.model.map(h).to_numpy()
        rb["primary"] = (rb.measure == "reversals") & (rb.stratum == "high") & (parser == "lenient")
        rb.to_csv(OUT / f"rubric_named_vs_irrelevant_{parser}.csv", index=False)
        RB[parser] = rb
    pd.DataFrame(CUTS).to_csv(OUT / "strata_cutpoints.csv", index=False)
    A = pd.DataFrame(ANCH); A.to_csv(OUT / "anchor_reproduction.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 1000); pd.set_option("display.max_columns", 40)
    log("\n-- tercile cut points of baseline |c| (2,938 pairs)"); log(pd.DataFrame(CUTS).to_string(index=False))
    for parser in ("lenient", "strict"):
        r = pd.DataFrame(R[parser])
        log(f"\n-- reversals by baseline |c| tercile (low/mid/high), {parser}")
        log(r.pivot_table(index=["contrast"], columns=["model", "stratum"], values="reversals", aggfunc="sum")
            .reindex(columns=T3 + ["all"], level=1).to_string())
        log(f"\n-- fixed-order flips by baseline |c| tercile, {parser}")
        log(r.pivot_table(index=["contrast"], columns=["model", "stratum"], values="flips", aggfunc="sum")
            .reindex(columns=T3 + ["all"], level=1).to_string())
        k = pd.DataFrame(K[parser])
        log(f"\n-- share of reversals removed by keeping the top k% baseline |c| (pct), {parser}")
        log(k.pivot_table(index="contrast", columns=["model", "keep_top_pct"], values="reversals_removed_pct").round(1).to_string())
        log(f"\n-- rubric-named minus rubric-irrelevant reversal/flip rate by stratum (pp), {parser}")
        log(RB[parser][["model", "measure", "stratum", "named_count", "named_den", "irrelevant_count", "irrelevant_den",
                        "diff_pp", "lo_pp", "hi_pp", "holm_p", "primary"]].round(4).to_string(index=False))
    log("\n-- anchor reproduction (3,000 presented pairs, recorded 'margin' field, lenient, joint-accepted terciles)")
    log(A.to_string(index=False))
    (OUT / "validation.log").write_text("\n".join(lines) + "\nE14_A03_OK\n")
    print("E14_A03_OK")


if __name__ == "__main__":
    main()
