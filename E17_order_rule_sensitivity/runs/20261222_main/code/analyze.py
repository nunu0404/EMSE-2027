#!/usr/bin/env python3
"""E17 R1-R5 (see ../protocol.md). Loaders, parsers and bootstrap weights are those of the source experiments. Prints E17_ANALYZE_OK."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; ROOT = RUN.parents[2]; OUT = RUN/"analysis"
sys.path.insert(0, str(ROOT/"E14_cpu_reanalyses/runs/20261220_main/code"))
import a01_common as C  # noqa: E402
S, F = C.S, C.F
PN = {"strict": "single_line", "lenient": "last_verdict"}
CH = {"Friendly theme": F.cond("friendly_light", 20, 80), "monochrome theme": F.cond("mono_light", 20, 80), "24 px": F.cond("monokai_dark", 24, 80),
      "60 columns": F.cond("monokai_dark", 20, 60), "indentation hidden": "no_indent", "blank lines hidden": "no_blank_lines",
      "blur sigma 1": "gaussian_sigma_1", "blur sigma 2": "gaussian_sigma_2", "blur sigma 4": "gaussian_sigma_4"}
W60, THEMES = CH["60 columns"], ["Friendly theme", "monochrome theme"]
COLS = "item,model,parser,change,bin,n_pairs,n_changed,n_tie,estimate,ci_low,ci_high,unit,note".split(",")
A03 = ROOT/"E14_cpu_reanalyses/runs/20261220_main/analysis/A03"


def one(key):
    name = C.NAMES[key]; rows, lang_rows, cuts, ties, checks = [], [], [], [], []
    calls = C.load_model(key, lambda m="": None, check=False)
    g = C.E.gold(); clus = S.snippet_clusters(); lw = None
    lab = pd.read_csv(C.LABEL_DIR/"rq2_pairs_3000_seed42.csv").set_index("protocol_pair_id")
    miss = calls.assign(x=calls.margin.isna()).groupby(["condition", "pair_id"]).x.any()

    def add(item, parser, change, bin_, n, k, tie, num=None, den=None, est=None, bt=None, unit="%", note=""):
        lo = hi = ""
        if num is not None:
            bt = 100*C.boot_ratio(lw, num.astype(float), den.astype(float)); est = 100*num.sum()/den.sum() if den.sum() else np.nan
        if bt is not None: lo, hi = S.ci(bt)
        rows.append(dict(zip(COLS, (item, name, parser, change, bin_, n, k, tie, "" if est is None else est, lo, hi, unit, note)))); return est, bt

    def by_lang(item, parser, change, vec):  # equal-weight language mean of a per-pair indicator (or difference)
        pt = np.mean([vec[lw[l][0]].mean() for l in C.LANGS])
        bt = np.mean([(lw[l][1] @ vec[lw[l][0]])/lw[l][1].sum(1) for l in C.LANGS], axis=0); lo, hi = S.ci(bt)
        lang_rows.append(dict(item=item, model=name, parser=parser, change=change, estimate=100*pt, ci_low=100*lo, ci_high=100*hi,
                              **{f"n_{l}": int(vec[lw[l][0]].sum()) for l in C.LANGS}))

    for parser in ("strict", "lenient"):
        pn = PN[parser]; t = C.by_condition(C.pairs(calls, parser, g)); b = t[C.BASE]; n = len(b); assert n == 2938
        if lw is None: lw = C.lang_weights(b, clus)
        one_ = np.ones(n); absc = b.c.abs().to_numpy(); ms = {c: miss.loc[c].loc[b.index].to_numpy() for c in [C.BASE, *CH.values()]}
        none = {c: (t[c].c.to_numpy() == 0) for c in ms}; assert all((none[c] | ~ms[c]).all() for c in ms)
        acc = {c: t[c].accepted.to_numpy() for c in ms}; sel = {c: t[c].sel_ab.to_numpy(dtype=object) for c in ms}
        rev = {c: acc[C.BASE] & acc[c] & (sel[C.BASE] != sel[c]) for c in CH.values()}
        ent = {c: acc[C.BASE] & ~acc[c] for c in CH.values()}; ext = {c: ~acc[C.BASE] & acc[c] for c in CH.values()}
        # sanity: on accepted pairs the sign of c is the accepted snippet
        for c in ms:
            s = np.where(t[c].c > 0, t[c].snippet_i, t[c].snippet_j); bad = acc[c] & ~none[c] & (s != sel[c])
            checks.append(dict(model=name, parser=pn, condition=C.short(c), accepted=int(acc[c].sum()), accepted_c_zero=int((acc[c] & none[c]).sum()), accepted_sign_differs=int(bad.sum())))
        # R1
        cut3 = np.quantile(absc, [1/3, 2/3]); med = np.quantile(absc, .5); b3 = np.where(absc <= cut3[0], "low", np.where(absc <= cut3[1], "mid", "high"))
        J, V = acc[C.BASE] & acc[W60], rev[W60]
        src = pd.read_csv(A03/f"strata_tercile_{parser}.csv"); src = src[(src.model == name) & (src.condition == W60)].set_index("stratum")
        for x in ("low", "mid", "high"):
            m = b3 == x; e, bt = add("R1_tercile", pn, "60 columns", x, int((J & m).sum()), int((V & m).sum()), int((none[C.BASE] & J & m).sum()), V & m, J & m,
                                     note=f"n_pairs = accepted at both widths; pairs of the bin: {int(m.sum())}")
            r = src.loc[x]; assert (int(r.n_pairs), int(r.reversals_den), int(r.reversals)) == (int(m.sum()), int((J & m).sum()), int((V & m).sum()))
            assert np.allclose([e, *S.ci(bt)], [r.reversals_rate_pct, r.reversals_lo, r.reversals_hi], atol=1e-9)
        keep = absc >= med; sc = pd.read_csv(A03/f"screening_{parser}.csv"); r = sc[(sc.model == name) & (sc.condition == W60) & (sc.keep_top_pct == 50)].iloc[0]
        add("R1_top_half_reversals_removed", pn, "60 columns", "|c| >= median", int(V.sum()), int((V & ~keep).sum()), int((none[C.BASE] & V).sum()), V & ~keep, V, note="n_pairs = reversals; n_changed = reversals removed")
        add("R1_top_half_verdicts_dropped", pn, "60 columns", "|c| >= median", int(J.sum()), int((J & ~keep).sum()), int((none[C.BASE] & J).sum()), J & ~keep, J, note="n_pairs = accepted at both widths; n_changed = dropped")
        assert (int(r.reversals), int(r.reversals_removed), int(r.joint_accepted), int(r.joint_accepted_removed)) == (int(V.sum()), int((V & ~keep).sum()), int(J.sum()), int((J & ~keep).sum()))
        if parser == "strict":
            cuts.append(dict(model=name, n_pairs=n, tercile_cut_1=cut3[0], tercile_cut_2=cut3[1], median=med, bin_low=f"|c| <= {cut3[0]:g}", bin_mid=f"{cut3[0]:g} < |c| <= {cut3[1]:g}",
                             bin_high=f"|c| > {cut3[1]:g}", **{f"n_{x}": int((b3 == x).sum()) for x in ("low", "mid", "high")}, n_kept_top_half=int(keep.sum()),
                             n_c_zero=int((none[C.BASE] & ~ms[C.BASE]).sum()), n_score_missing=int(ms[C.BASE].sum()), distinct_abs_c=len(np.unique(absc))))
            # R2 (parser-independent)
            chg = {}
            for lbl, c in CH.items():
                tie = none[C.BASE] | none[c]; chg[lbl] = ~tie & (np.sign(b.c.to_numpy()) != np.sign(t[c].c.to_numpy()))
                ties.append(dict(model=name, change=lbl, c_zero_baseline=int((none[C.BASE] & ~ms[C.BASE]).sum()), missing_baseline=int(ms[C.BASE].sum()),
                                 c_zero_changed=int((none[c] & ~ms[c]).sum()), missing_changed=int(ms[c].sum()), no_choice_either=int(tie.sum())))
                add("R2_choice_changed", "any (score only)", lbl, "", n, int(chg[lbl].sum()), int(tie.sum()), chg[lbl], one_); by_lang("R2_choice_changed", "any", lbl, chg[lbl].astype(float))
            for th in THEMES:
                d = chg["60 columns"].astype(float) - chg[th]; add("R2_difference", "any (score only)", f"60 columns - {th}", "", n, int(d.sum()), "", d, one_, unit="pp", note="n_changed = difference of the counts")
                by_lang("R2_difference", "any", f"60 columns - {th}", d)
        # R5
        rc = {c: ent[c] | ext[c] for c in CH.values()}
        for item, v in (("R5_reversal", rev), ("R5_review_change", rc), ("R5_review_entry", ent), ("R5_review_exit", ext)):
            for lbl in ["60 columns", *THEMES]: add(item, pn, lbl, "", n, int(v[CH[lbl]].sum()), int(none[C.BASE].sum()), v[CH[lbl]], one_)
            for th in THEMES:
                d = v[W60].astype(float) - v[CH[th]]; add(item + "_difference", pn, f"60 columns - {th}", "", n, int(d.sum()), "", d, one_, unit="pp", note="n_changed = difference of the counts")
                by_lang(item + "_difference", pn, f"60 columns - {th}", d)
        # R3
        gp = g.loc[b.index].to_numpy(); wrong = acc[C.BASE] & (sel[C.BASE] != gp); same = acc[C.BASE] & acc[W60] & (sel[C.BASE] == sel[W60]); K = int(same.sum())
        a = np.where(acc[C.BASE], absc, -1.0); cut = np.sort(a)[::-1][K-1]; above, at = a > cut, (a == cut); w = above + at*((K - above.sum())/at.sum()); assert abs(w.sum() - K) < 1e-9
        for rule, u in (("order check at 80 columns", acc[C.BASE].astype(float)), ("same verdict at 80 and 60 columns", same.astype(float)), ("order check + |c| cut, same volume", w)):
            nt = f"cut |c| {cut:g}; {int(at.sum())} accepted pairs at the cut, {K - int(above.sum())} places" if "cut" in rule else ""
            add("R3_automatic", pn, "60 columns", rule, n, round(float(u.sum()), 2), int((none[C.BASE] & (u > 0)).sum()), u, one_, note=nt)
            add("R3_disagree_with_human", pn, "60 columns", rule, round(float(u.sum()), 2), round(float((u*wrong).sum()), 2), "", u*wrong, u, note=nt)
            add("R3_reversals_left_at_60", pn, "60 columns", rule, round(float(u.sum()), 2), round(float((u*rev[W60]).sum()), 2), "", u*rev[W60], u, note=nt)
        d = (w - same)*wrong; add("R3_disagree_difference", pn, "60 columns", "|c| cut - same verdict", n, round(float(d.sum()), 2), "", d, one_, unit="pp", note="difference in disagreements / 2,938; selections fixed")
        # R4
        z = lab.abs_z_diff.loc[b.index].to_numpy(); q = np.quantile(z, [1/3, 2/3]); z3 = np.where(z <= q[0], "low", np.where(z <= q[1], "mid", "high")); df = ~acc[C.BASE]; keepb = {}
        for x in ("low", "mid", "high"):
            m = z3 == x; rng_ = f"rating difference {z[m].min():.3f}-{z[m].max():.3f}"; keepb[x] = add("R4_deferral", pn, "", x, int(m.sum()), int((df & m).sum()), int((none[C.BASE] & m).sum()), df & m, m, note=rng_)
        e = keepb["low"][0] - keepb["high"][0]; add("R4_deferral_difference", pn, "", "low - high", "", "", "", est=e, bt=keepb["low"][1] - keepb["high"][1], unit="pp")
        dg = lab.difficulty.loc[b.index].to_numpy()
        for x in ("near", "middle", "far"):
            m = dg == x; add("R4_deferral_label_groups", pn, "", x, int(m.sum()), int((df & m).sum()), int((none[C.BASE] & m).sum()), df & m, m, note="near 0.2-0.5, middle 0.5-1.0, far from 1.0")
    return rows, lang_rows, cuts, ties, checks


def rq1():
    d = pd.read_csv(ROOT/"E1_text_vs_image/results_dornfix/paired.csv", low_memory=False); d = d[d.scope == "full"]; rng = np.random.default_rng(S.SEED); W = {}
    names = C.NAMES; ref = d[d.model_key == "qwen"].reset_index(drop=True); assert len(ref) == 8809
    for l in C.LANGS:
        x = ref[ref.language == l]; cl = np.unique(np.concatenate([x.cluster_i, x.cluster_j])); ix = {c: k for k, c in enumerate(cl)}; gi, gj = x.cluster_i.map(ix).to_numpy(), x.cluster_j.map(ix).to_numpy(); G = len(cl); parts = []
        for s in range(0, S.B, 500):
            k = rng.multinomial(G, np.full(G, 1.0/G), size=500).astype(np.float32); parts.append(k[:, gi]*k[:, gj])
        W[l] = (x.index.to_numpy(), np.concatenate(parts))
    pub = pd.read_csv(ROOT/"E1_text_vs_image/results_dornfix/paired_deltas_ci.csv"); rows, lr, ties, chk = [], [], [], []

    def boot(v): return sum(W[l][1] @ v[W[l][0]].astype(np.float32) for l in C.LANGS).astype(float)/sum(W[l][1].sum(1, dtype=np.float64) for l in C.LANGS)
    def lang(v): return np.mean([(W[l][1] @ v[W[l][0]].astype(np.float32)).astype(float)/W[l][1].sum(1, dtype=np.float64) for l in C.LANGS], axis=0)
    for key in C.MODELS:
        x = d[d.model_key == key].reset_index(drop=True); assert (x.protocol_pair_id == ref.protocol_pair_id).all(); n = len(x)
        ct, ci = x.text_content_margin_c.to_numpy(float), x.image_rerun_content_margin_c.to_numpy(float); mt, mi = np.isnan(ct), np.isnan(ci)
        tie = mt | mi | (ct == 0) | (ci == 0); ch = ~tie & (np.sign(ct) != np.sign(ci)); lo, hi = S.ci(100*boot(ch))
        rows.append(dict(zip(COLS, ("R2_rq1_choice_changed", names[key], "last_verdict", "source text -> image (matched environment)", "", n, int(ch.sum()), int(tie.sum()), 100*ch.mean(), lo, hi, "%", ""))))
        at, ai = x.text_accepted.astype(bool).to_numpy(), x.image_rerun_accepted.astype(bool).to_numpy(); rv = at & ai & (x.text_strict_choice != x.image_rerun_strict_choice).to_numpy(); lo, hi = S.ci(100*boot(rv))
        rows.append(dict(zip(COLS, ("R2_rq1_reversal_order_check", names[key], "last_verdict", "source text -> image (matched environment)", "", n, int(rv.sum()), "", 100*rv.mean(), lo, hi, "%", "for comparison: accepted in both, different snippet"))))
        b = 100*lang(ch); lr.append(dict(item="R2_rq1_choice_changed", model=names[key], parser="last_verdict", change="source text -> image", estimate=100*np.mean([ch[W[l][0]].mean() for l in C.LANGS]), ci_low=S.ci(b)[0], ci_high=S.ci(b)[1], **{f"n_{l}": int(ch[W[l][0]].sum()) for l in C.LANGS}))
        ties.append(dict(model=names[key], change="source text -> image", c_zero_baseline=int((ct == 0).sum()), missing_baseline=int(mt.sum()), c_zero_changed=int((ci == 0).sum()), missing_changed=int(mi.sum()), no_choice_either=int(tie.sum())))
        dv = (~ai).astype(float) - (~at); q = 100*lang(dv); p = pub[(pub.scope == "full") & (pub.image_arm == "image") & (pub.model_key == key) & (pub.language == "equal_weight_mean") & (pub.metric == "rejection")].iloc[0]
        chk.append((key, S.ci(q), (p.ci95_lo, p.ci95_hi))); assert np.allclose(S.ci(q), (p.ci95_lo, p.ci95_hi), atol=2e-4), chk[-1]
    print("RQ1 bootstrap reproduces the five published deferral intervals (max |d|", max(abs(a - b) for _, u, v in chk for a, b in zip(u, v)), "pp)")
    return rows, lr, ties


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as ex:
        f1 = ex.submit(rq1); res = list(ex.map(one, C.MODELS)); r1, l1, t1 = f1.result()
    rows = pd.DataFrame([x for r in res for x in r[0]] + r1, columns=COLS); rows.to_csv(OUT/"all_rows.csv", index=False)
    for it in ("R1", "R2", "R3", "R4", "R5"): rows[rows["item"].str.startswith(it)].to_csv(OUT/f"{it}.csv", index=False)
    pd.DataFrame([x for r in res for x in r[1]] + l1).to_csv(OUT/"language_mean_rows.csv", index=False)
    pd.DataFrame([x for r in res for x in r[2]]).to_csv(OUT/"R1_cut_points.csv", index=False)
    pd.DataFrame([x for r in res for x in r[3]] + t1).to_csv(OUT/"R2_no_choice_counts.csv", index=False)
    k = pd.DataFrame([x for r in res for x in r[4]]); k.to_csv(OUT/"check_sign_vs_accepted.csv", index=False)
    print("accepted pairs whose sign of c differs from the accepted snippet:", int(k.accepted_sign_differs.sum()), "of", int(k.accepted.sum()), "| accepted with c = 0:", int(k.accepted_c_zero.sum()))
    print("R1 equals E14 A03 (counts, rates and intervals) for five judges and both parsers"); print("E17_ANALYZE_OK", len(rows))
