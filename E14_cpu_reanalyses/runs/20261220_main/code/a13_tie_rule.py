#!/usr/bin/env python3
"""E14 A13 -- scoring consistency: one tie rule wherever random completion is the comparator
(exploratory / post hoc; protocol.md section A13).

Rule. An averaged (order-averaged logit) decision is 'undecided' when the averaged margin is exactly zero (tie) or
cannot be formed (a call has no verdict-token logit: missing). Primary: undecided pairs get 0.5 credit, the same
credit random completion gives a deferred pair. Sensitivity: undecided pairs count as errors. A third point-only
column gives ties 0.5 and missing margins 0 (the literal 'exact-zero only' reading), so the two readings can be told
apart where missing margins occur. Random completion = K/N + (1 - V/N)/2 (accepted-correct share plus half the
deferred share), as in every source analysis. Gain = averaged accuracy - random completion.

Sections (each with the source experiment's own bootstrap; checks against the reported numbers are in validation.log):
  E1  results_dornfix/paired.csv          averaged accuracy, random completion, gain; image - text deltas
  E7  five-judge grid raw (2,938 pairs)    D, E, S, random completion, gain per condition; D deltas vs baseline + Holm
  E2  analysis{,_lenient}_dornfix/pair_level.csv (two runs)  logit averaged accuracy vs random completion per placement
  E3  analysis_dornfix/pair_level.csv      logit accuracy vs random completion per route (pooled over repeats)
  E12 analysis/pair_outcomes.csv (two runs) score-mean agreement vs random completion (no bootstrap in the source)
Also writes the bootstrap B / seed inventory of the analysis code (bootstrap_inventory.csv).
usage: a13_tie_rule.py   (prints E14_A13_OK)"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a02_lib import (BASE, E1, E7O, LANGS, MODELS, NAMES, RAWDIR, ROOT, RUN, S, grid_tables,  # noqa: E402
                     load_e7_calls, rq2_labels, to_pairs)
from a02_noise_floors import e1_weights  # noqa: E402  (replica of e1_analyze.bootstrap_weights)

OUT = RUN / "analysis/A13"
OUT.mkdir(parents=True, exist_ok=True)
LOG: list[str] = []
E2R = ROOT / "E2_E6/E2/runs"
E3R = ROOT / "E2_E6/E3/runs/20261216_main"
E12R = ROOT / "E12_brown_comparisons/runs"


def log(m=""):
    print(m, flush=True); LOG.append(str(m))


def summarise(per_lang: dict, W: dict, lang_of: np.ndarray | None = None):
    """per_lang: lang -> value vector (one entry per pair, no NaN). -> point and replicates per language + mean."""
    out = {}
    for l in LANGS:
        v = per_lang[l]
        out[l] = (float(v.mean()), (W[l] @ v) / W[l].sum(1))
    out["equal_weight_mean"] = (float(np.mean([out[l][0] for l in LANGS])), np.mean([out[l][1] for l in LANGS], axis=0))
    return out


def row_for(stats_: dict, name: str, lang: str, scale=100.0) -> dict:
    pt, bt = stats_[lang]
    lo, hi = S.ci(bt)
    return {name: scale * pt, name + "_lo": scale * lo, name + "_hi": scale * hi}


# ======================================================================== E1
def section_e1(rows, drows, checks):
    P = pd.read_csv(E1 / "results_dornfix/paired.csv", low_memory=False)
    M = pd.read_csv(E1 / "results_dornfix/metrics_by_model_language.csv")
    Dl = pd.read_csv(E1 / "results_dornfix/paired_deltas_ci.csv")
    arms = {"archive": "image_archive", "image": "image_rerun", "text": "text"}
    for scope in ("pilot", "full"):
        for m in MODELS:
            pm = P[P.model_key == m].reset_index(drop=True)
            if scope == "pilot":
                pm = pm[pm.pilot.astype(bool)].reset_index(drop=True)
            W = e1_weights(pm[["protocol_pair_id", "language", "cluster_i", "cluster_j"]], np.ones(len(pm), bool))
            lang = pm.language.to_numpy()
            store = {}
            for arm, pre in arms.items():
                c = pm[f"{pre}_content_margin_c"].astype(float).to_numpy()
                hp_i = (pm.human_preference == pm.snippet_i).to_numpy()
                dec = (c > 0) & hp_i | (c < 0) & ~hp_i
                assert (dec == pm[f"{pre}_avg_correct"].astype(bool).to_numpy()).all()
                tie, miss = c == 0, np.isnan(c)
                acc = pm[f"{pre}_accepted"].astype(bool).to_numpy(); k = pm[f"{pre}_accepted_correct"].astype(bool).to_numpy()
                rc = k + 0.5 * ~acc
                vec = {"avg_err": dec * 1.0, "avg_half": dec + 0.5 * (tie | miss), "rc": rc}
                vec["gain_err"] = vec["avg_err"] - rc; vec["gain_half"] = vec["avg_half"] - rc
                st = {k_: summarise({l: v[lang == l] for l in LANGS}, W) for k_, v in vec.items()}
                store[arm] = st
                for l in LANGS + ["equal_weight_mean"]:
                    ix = lang == l if l in LANGS else np.ones(len(pm), bool)
                    r = dict(section="E1", source="E1 results_dornfix", scope=scope, model=NAMES[m], arm=arm,
                             parser="E1 runner parser", language=l, n_pairs=int(ix.sum()), ties=int(tie[ix].sum()),
                             missing=int(miss[ix].sum()))
                    for k_ in ("avg_half", "avg_err", "rc", "gain_half", "gain_err"):
                        r.update(row_for(st[k_], k_, l))
                    gm = (dec + 0.5 * tie - rc)
                    r["gain_half_ties_only_point"] = 100 * (gm[ix].mean() if l in LANGS else np.mean([gm[lang == q].mean() for q in LANGS]))
                    rows.append(r)
                    ref = M[(M.scope == scope) & (M.model_key == m) & (M.input == arm) & (M.language == l)].iloc[0]
                    for mine, theirs in (("avg_err", "average_accuracy"), ("rc", "random_completion"),
                                         ("gain_err", "average_minus_random_completion")):
                        for suf, tsuf in (("", "_pct"), ("_lo", "_ci_lo"), ("_hi", "_ci_hi")):
                            checks.append(("E1", abs(r[mine + suf] - ref[theirs + tsuf])))
            for img in ("archive", "image"):
                for k_ in ("avg_half", "avg_err", "gain_half", "gain_err"):
                    for l in LANGS + ["equal_weight_mean"]:
                        pt = store[img][k_][l][0] - store["text"][k_][l][0]
                        bt = store[img][k_][l][1] - store["text"][k_][l][1]
                        lo, hi = S.ci(bt)
                        drows.append(dict(section="E1", scope=scope, model=NAMES[m], contrast=f"{img} - text", metric=k_,
                                          language=l, delta_pp=100 * pt, lo=100 * lo, hi=100 * hi, bootstrap_p=S.boot_p(bt)))
                        theirs = {"avg_err": "average_accuracy", "gain_err": "average_minus_random_completion"}.get(k_)
                        if theirs:
                            ref = Dl[(Dl.scope == scope) & (Dl.image_arm == img) & (Dl.model_key == m) & (Dl.language == l)
                                     & (Dl.metric == theirs)].iloc[0]
                            for a, b in ((100 * pt, ref.image_minus_text_pp), (100 * lo, ref.ci95_lo), (100 * hi, ref.ci95_hi)):
                                checks.append(("E1 deltas", abs(a - b)))


# ======================================================================== E7
def section_e7(rows, drows, checks):
    lab = rq2_labels(); keep = pd.Index(sorted(lab.protocol_pair_id))
    gold = lab.set_index("protocol_pair_id").human_preference
    ids = {l: sorted(lab[lab.language == l].protocol_pair_id) for l in LANGS}
    clus = S.snippet_clusters(); si = lab.set_index("protocol_pair_id")
    W = {l: S.pair_weights(clus[si.loc[ids[l], "snippet_i"]].to_numpy(), clus[si.loc[ids[l], "snippet_j"]].to_numpy(),
                           np.random.default_rng(S.SEED)) for l in LANGS}
    CM = pd.read_csv(E7O / "analysis_dornfix/condition_metrics.csv")
    DV = pd.read_csv(E7O / "analysis_dornfix/delta_vs_baseline.csv")
    for m in MODELS:
        calls = load_e7_calls(RAWDIR[m], m)
        for parser in ("strict", "lenient"):
            T = grid_tables(to_pairs(calls, parser), keep)
            st_all = {}
            for cnd, t in T.items():
                vecs = {k: {} for k in ("D_half", "D_err", "E", "S", "rc", "gain_half", "gain_err")}
                cnt = {}
                for l in LANGS:
                    q = t.loc[ids[l]]
                    a, b = q.sel_ab.to_numpy(dtype=object), q.sel_ba.to_numpy(dtype=object)
                    ok = np.array([isinstance(x, str) for x in a]) & np.array([isinstance(x, str) for x in b])
                    acc = ok & (a == b)
                    g = gold.loc[ids[l]].to_numpy()
                    corr = acc & (a == g)
                    c = ((q.m_ab - q.m_ba) / 2).to_numpy(dtype=float)
                    gs = np.where(g == q.snippet_i.to_numpy(), 1.0, -1.0)
                    tie, miss = c == 0, np.isnan(c)
                    dec = (np.sign(np.nan_to_num(c)) == gs) & ~tie & ~miss
                    vecs["D_err"][l] = dec * 1.0
                    vecs["D_half"][l] = dec + 0.5 * (tie | miss)
                    vecs["E"][l] = corr * 1.0; vecs["S"][l] = (~acc) * 1.0
                    vecs["rc"][l] = corr + 0.5 * ~acc
                    vecs["gain_half"][l] = vecs["D_half"][l] - vecs["rc"][l]
                    vecs["gain_err"][l] = vecs["D_err"][l] - vecs["rc"][l]
                    cnt[l] = (len(q), int(tie.sum()), int(miss.sum()), float((dec + 0.5 * tie - vecs["rc"][l]).mean()))
                st = {k: summarise(v, W) for k, v in vecs.items()}
                st_all[cnd] = st
                for l in LANGS + ["equal_weight_mean"]:
                    n_ = sum(cnt[q][0] for q in LANGS) if l not in LANGS else cnt[l][0]
                    r = dict(section="E7", source="E7 five-judge grid (20261217_other_models raw, 2,938 pairs)",
                             scope="grid", model=NAMES[m], arm=cnd, parser=parser, language=l, n_pairs=n_,
                             ties=sum(cnt[q][1] for q in LANGS) if l not in LANGS else cnt[l][1],
                             missing=sum(cnt[q][2] for q in LANGS) if l not in LANGS else cnt[l][2])
                    for k in ("D_half", "D_err", "E", "S", "rc", "gain_half", "gain_err"):
                        r.update(row_for(st[k], k, l))
                    r["gain_half_ties_only_point"] = 100 * (cnt[l][3] if l in LANGS else np.mean([cnt[q][3] for q in LANGS]))
                    rows.append(r)
                    ref = CM[(CM.model == NAMES[m]) & (CM.parser == parser) & (CM.condition == cnd) & (CM.language == l)].iloc[0]
                    for mine, theirs in (("D_half", "D"), ("E", "E"), ("S", "S")):
                        for suf in ("", "_lo", "_hi"):
                            checks.append(("E7", abs(r[mine + suf] - 100 * ref[theirs + suf])))
            # D deltas vs baseline under both rules, Holm within (model, parser, language, rule) over 16 conditions
            for rule in ("D_half", "D_err", "gain_half", "gain_err"):
                for l in LANGS + ["equal_weight_mean"]:
                    ps, fam = {}, []
                    for cnd in sorted(st_all):
                        if cnd == BASE:
                            continue
                        pt = st_all[cnd][rule][l][0] - st_all[BASE][rule][l][0]
                        bt = st_all[cnd][rule][l][1] - st_all[BASE][rule][l][1]
                        ps[cnd] = S.boot_p(bt); lo, hi = S.ci(bt)
                        fam.append(dict(section="E7", scope="grid", model=NAMES[m], parser=parser, contrast=f"{cnd} - baseline",
                                        metric=rule, language=l, delta_pp=100 * pt, lo=100 * lo, hi=100 * hi, bootstrap_p=ps[cnd]))
                    h = S.holm(ps)
                    for x in fam:
                        x["holm_p"] = h[x["contrast"].split(" - ")[0]]
                        if rule == "D_half":
                            ref = DV[(DV.model == NAMES[m]) & (DV.parser == parser) & (DV.language == l) & (DV.metric == "D")
                                     & (DV.condition == x["contrast"].split(" - ")[0])].iloc[0]
                            for a, b in ((x["delta_pp"], ref.delta_pp), (x["lo"], ref.lo_pp), (x["hi"], ref.hi_pp), (x["holm_p"], ref.holm_p)):
                                checks.append(("E7 D deltas", abs(a - b)))
                    drows.extend(fam)
        log(f"  E7 {NAMES[m]} done")


# ======================================================================== E2
def section_e2(rows, checks):
    cells = ["XY_A", "XY_B", "YX_A", "YX_B"]
    clus = S.snippet_clusters()
    for run in ("20261216_main", "20261217_p0_unchanged"):
        for parser, sub in (("strict", "analysis_dornfix"), ("lenient", "analysis_lenient_dornfix")):
            PL = pd.read_csv(E2R / run / sub / "pair_level.csv", low_memory=False)
            SM = pd.read_csv(E2R / run / sub / "summary.csv")
            first = PL[PL.model == PL.model.iloc[0]]
            rng = np.random.default_rng(S.SEED)
            W = {l: S.pair_weights(clus[first[first.language == l].X].to_numpy(), clus[first[first.language == l].Y].to_numpy(), rng)
                 for l in LANGS}
            for m, q in PL.groupby("model", sort=False):
                assert (q.pair.to_numpy() == first.pair.to_numpy()).all()
                lang = q.language.to_numpy(); hp_x = (q.human_preference == q.X).to_numpy()
                for route in ("image", "source"):
                    x = q[[f"{route}_{c}_x" for c in cells]].to_numpy(dtype=float)
                    mg = q[[f"{route}_{c}_marginX" for c in cells]].to_numpy(dtype=float)
                    for placement, (c1, c2) in (("first=A", (0, 3)), ("first=B", (1, 2))):
                        a, b = x[:, c1], x[:, c2]
                        both = ~np.isnan(a) & ~np.isnan(b); acc = both & (a == b)
                        corr = acc & ((a == 1) == hp_x)
                        ms = (mg[:, c1] + mg[:, c2]) / 2
                        miss = np.isnan(ms); tie = ~miss & (ms == 0)
                        dec = ~miss & ~tie & ((ms > 0) == hp_x)
                        rc = corr + 0.5 * ~acc
                        vec = {"avg_half": dec + 0.5 * (tie | miss), "avg_err": dec * 1.0, "rc": rc}
                        vec["gain_half"] = vec["avg_half"] - rc; vec["gain_err"] = vec["avg_err"] - rc
                        st = {k: summarise({l: v[lang == l] for l in LANGS}, W) for k, v in vec.items()}
                        gm = dec + 0.5 * tie - rc
                        for l in LANGS + ["equal_weight_mean"]:
                            ix = lang == l if l in LANGS else np.ones(len(q), bool)
                            r = dict(section="E2", source=f"E2 {run} {sub}", scope=run, model=NAMES[m], arm=f"{route} [{placement}]",
                                     parser=parser, language=l, n_pairs=int(ix.sum()), ties=int(tie[ix].sum()), missing=int(miss[ix].sum()))
                            for k in vec:
                                r.update(row_for(st[k], k, l))
                            r["gain_half_ties_only_point"] = 100 * (gm[ix].mean() if l in LANGS else np.mean([gm[lang == z].mean() for z in LANGS]))
                            rows.append(r)
                            ll = "all" if l == "equal_weight_mean" else l
                            for mine, metric in (("rc", f"random_completion_K_over_N_plus_half_rejected[{placement}]"),
                                                 ("avg_err", f"logit_average_accuracy_over_N[{placement}]")):
                                ref = SM[(SM.model == m) & (SM.route == route) & (SM.metric == metric) & (SM.language == ll)].iloc[0]
                                for suf, col in (("", "estimate"), ("_lo", "ci95_lo"), ("_hi", "ci95_hi")):
                                    checks.append(("E2", abs(r[mine + suf] - ref[col])))


# ======================================================================== E3
def section_e3(rows, checks):
    PL = pd.read_csv(E3R / "analysis_dornfix/pair_level.csv", low_memory=False)
    SM = pd.read_csv(E3R / "analysis_dornfix/summary.csv")
    jobs = pd.read_csv(ROOT / "E2_E6/E3/jobs.csv")
    pairs = jobs[(jobs.route == "image") & (jobs.order == "AB")][["pair", "language", "first", "second"]]
    pairs = pairs[pairs.pair.isin(set(PL.pair))]
    clus = S.snippet_clusters(); rng = np.random.default_rng(S.SEED)
    W, idx = {}, {}
    for l in LANGS:
        ps = pairs[pairs.language == l]
        idx[l] = ps.pair.tolist()
        W[l] = S.pair_weights(clus[ps["first"]].to_numpy(), clus[ps["second"]].to_numpy(), rng)
    PL["und"] = (PL.logit_status != "ok").astype(float)
    PL["tie"] = (PL.logit_status == "tie").astype(float)
    for route in [r for r in SM.route.unique()]:
        q = PL[PL.route == route]
        pm = q.groupby("pair").agg(acc=("accepted", "mean"), K=("K", "mean"), lc=("logit_correct", "mean"),
                                   und=("und", "mean"), tie=("tie", "mean"))
        vec = {"avg_err": {}, "avg_half": {}, "rc": {}, "gain_err": {}, "gain_half": {}}
        cnt = {}
        for l in LANGS:
            z = pm.reindex(idx[l])
            assert not z.isna().any().any()
            rc = z.K + (1 - z.acc) / 2
            vec["avg_err"][l] = z.lc.to_numpy(); vec["avg_half"][l] = (z.lc + 0.5 * z.und).to_numpy()
            vec["rc"][l] = rc.to_numpy()
            vec["gain_err"][l] = vec["avg_err"][l] - vec["rc"][l]; vec["gain_half"][l] = vec["avg_half"][l] - vec["rc"][l]
            g = q[q.pair.isin(idx[l])]
            cnt[l] = (len(idx[l]), int((g.logit_status == "tie").sum()), int((g.logit_status == "missing").sum()),
                      float((z.lc + 0.5 * z.tie - rc).mean()))
        st = {k: summarise(v, W) for k, v in vec.items()}
        for l in LANGS + ["equal_weight_mean"]:
            r = dict(section="E3", source="E3 20261216_main analysis_dornfix (pooled over 3 repeats)", scope="20261216_main",
                     model="Qwen2.5-VL-7B", arm=route, parser="strict", language=l,
                     n_pairs=cnt[l][0] if l in LANGS else sum(cnt[z][0] for z in LANGS),
                     ties=cnt[l][1] if l in LANGS else sum(cnt[z][1] for z in LANGS),
                     missing=cnt[l][2] if l in LANGS else sum(cnt[z][2] for z in LANGS))
            for k in vec:
                r.update(row_for(st[k], k, l))
            r["gain_half_ties_only_point"] = 100 * (cnt[l][3] if l in LANGS else np.mean([cnt[z][3] for z in LANGS]))
            rows.append(r)
            ll = "mean" if l == "equal_weight_mean" else l
            ref = SM[(SM.route == route) & (SM.language == ll)].iloc[0]
            for mine, theirs in (("rc", "random_completion"), ("avg_err", "logit_accuracy")):
                for suf in ("", "_lo", "_hi"):
                    checks.append(("E3", abs(r[mine + suf] - ref[theirs + suf])))


# ======================================================================== E12
def section_e12(rows):
    for run in ("20261218_main", "20261219_three_models"):
        PO = pd.read_csv(E12R / run / "analysis/pair_outcomes.csv")
        SM = pd.read_csv(E12R / run / "analysis/summary.csv")
        for (m, parser), q in PO.groupby(["model", "parser"], sort=False):
            n = len(q); assert n == 800
            acc = (q.category == "same_method").to_numpy()
            agree = (q.agree.astype(str) == "True").to_numpy()
            sag = (q.score_agree.astype(str) == "True").to_numpy()
            tie = (q.score_status == "tie").to_numpy(); miss = (q.score_status == "unavailable").to_numpy()
            rc = agree + 0.5 * ~acc
            ref = SM[(SM.model == m) & (SM.parser == parser)].iloc[0]
            assert abs(sag.mean() - ref.score_agree_share_all) < 1e-12 and abs(acc.mean() - ref.acceptance_rate) < 1e-12
            r = dict(section="E12", source=f"E12 {run} analysis/pair_outcomes.csv (no bootstrap in the source)", scope=run,
                     model=NAMES.get(m, m), arm="800 Brown pairs", parser=parser, language="all", n_pairs=n,
                     ties=int(tie.sum()), missing=int(miss.sum()),
                     avg_half=100 * (sag + 0.5 * (tie | miss)).mean(), avg_err=100 * sag.mean(), rc=100 * rc.mean())
            r["gain_half"] = r["avg_half"] - r["rc"]; r["gain_err"] = r["avg_err"] - r["rc"]
            r["gain_half_ties_only_point"] = 100 * (sag + 0.5 * tie - rc).mean()
            rows.append(r)


# ======================================================================== bootstrap inventory
INVENTORY = [
    # section, file (relative to the experiment root), pattern, B, seed, scheme note
    ("E1 RQ1 image vs text (results_dornfix)", "E1_text_vs_image/code/dornfix/e1_analyze.py", r"SEED, B = 20261216, 10000",
     "10,000", "20261216", "snippet-cluster pair weights; one generator per scope shared by java, python, cuda in turn; 500-replicate chunks, float32"),
    ("E1 strict-parser sensitivity", "E1_text_vs_image/code/dornfix/e1_strict_parser_sensitivity.py", r"default_rng\(stats\.SEED\)",
     "10,000 (stats.B)", "20261216", "common stats module"),
    ("E2 label/position (both runs)", "E2_E6/E2/runs/20261216_main/code/dornfix/e2_analyze.py", r"rng = np\.random\.default_rng\(S\.SEED\)",
     "10,000 (--reps default S.B)", "20261216", "one generator shared by the three languages in turn"),
    ("E3 routes", "E2_E6/E3/runs/20261216_main/code/dornfix/e3_analyze.py", r"rng = np\.random\.default_rng\(stats\.SEED\)",
     "10,000 (--reps default stats.B)", "20261216", "one generator shared by the three languages in turn"),
    ("E7 grid metrics and deltas", "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/code/dornfix/e7b_analyze.py",
     r"np\.random\.default_rng\(S\.SEED\)\)", "10,000 (S.B)", "20261216", "fresh generator per language"),
    ("E7 grid flips", "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/code/dornfix/e7_flips.py", r"np\.random\.default_rng\(S\.SEED\)\)",
     "10,000 (S.B)", "20261216", "fresh generator per language"),
    ("E8 reanalysis", "E8_reanalysis_existing_data/runs/20261217_main/code/dornfix/e8_analyze.py", r"default_rng\(S\.SEED( \+ 1)?\)",
     "10,000 (S.B)", "20261216 (and 20261217 for a second resampling)", "fresh generator per language"),
    ("E9 legibility", "E9_self_legibility/runs/20261218_main/code/dornfix/e9_analyze.py", r"default_rng\(20261217\); REPS = 2000",
     "2,000", "20261217", "own module"),
    ("E9X legibility (InternVL3.5)", "E9_self_legibility/runs/20261219_internvl3_5/code/dornfix/e9x_analyze.py",
     r"default_rng\(20261217\); REPS = 2000", "2,000", "20261217", "own module"),
    ("E10 glyph vs layout", "E10_glyph_vs_layout/runs/20261219_main/code/dornfix/e10_analyze.py", r"default_rng\(S\.SEED\)",
     "10,000 (S.B)", "20261216", "fresh generator per language"),
    ("E12 Brown comparisons", "E12_brown_comparisons/runs/20261219_three_models/code/e12_analyze.py", r"no test or interval",
     "none", "none", "per-participant and leave-one-method-out ranges instead of a bootstrap"),
    ("E13 API judges", "E13_frontier_api/runs/20261219_api3/code/e13_analyze.py", r"default_rng\(S\.SEED\), reps\)",
     "10,000 (--reps default S.B)", "20261216", "fresh generator per language"),
    ("archive: review follow-up E1", "original_archive/code/05_analysis/review_followups/analyze_e1.py", r"SEED = 20260730",
     "10,000 (BOOTSTRAP_REPS)", "20260730", "archived package; 250-replicate batches"),
    ("archive: RQ1 policy/baseline contrasts", "original_archive/code/05_analysis/rq1/policy_and_baseline_contrasts.py",
     r"PERMUTATION_SEED = SEED \+ 1", "10,000 (REPS)", "20260730 (permutations 20260731)", "archived package; fresh generator per language; 250-replicate blocks"),
    ("archive: Table 3 rating gap", "original_archive/code/05_analysis/rq1/table3_rating_gap.py", r"REPS, SEED = 10_000, 42",
     "10,000", "42", "archived package; one multinomial draw over all 552 snippets"),
    ("archive: Table 2b paired intervals", "original_archive/code/05_analysis/preliminary_study/table2b_paired_intervals.py",
     r"default_rng\(SEED\), batch=BLOCK", "100,000", "42", "archived package; fresh generator per comparison"),
    ("archive: GPT-5.4 modality contrasts", "original_archive/code/05_analysis/protocol_checks/gpt54_reasoning_modality_contrasts.py",
     r"REPS, SEED = 10_000, 42", "10,000", "42", "archived package"),
    ("archive: RQ2 logit decomposition", "original_archive/code/05_analysis/rq2/analyze_logit_decomposition.py", r"default_rng\(42\)",
     "no bootstrap", "42", "archived package; seed used for a 20,000-row subsample"),
    ("archive: RQ1 bundle", "original_archive/code/05_analysis/rq1/generate_rq1_bundle.py", r"default_rng\(42\)", "10,000 (BOOTSTRAP_REPS)", "42", "archived package"),
    ("archive: F7 baseline confirmation", "original_archive/code/05_analysis/rq1/run_f7_baseline_confirmation.py", r"SEED = 42",
     "10,000 (REPLICATES)", "42", "archived package"),
    ("archive: noise ceiling", "original_archive/code/05_analysis/shared/estimate_noise_ceiling.py", r"SEED = 42", "1,000 random half splits (N_SPLITS), not a bootstrap", "42", "archived package"),
    ("archive: multilanguage protocol check", "original_archive/code/02_inference/protocol_checks/analyze_multilang_results.py",
     r"N_BOOTSTRAP = 10000", "10,000", "42 (RNG_SEED)", "archived package"),
]


def inventory():
    out = []
    for sec, rel, pat, b, seed, note in INVENTORY:
        f = ROOT / rel
        hits = [(i + 1, ln.strip()) for i, ln in enumerate(f.read_text().splitlines()) if re.search(pat, ln)] if f.exists() else []
        out.append(dict(section=sec, file=rel, found=bool(hits), lines=";".join(str(h[0]) for h in hits),
                        evidence=hits[0][1][:160] if hits else "", B=b, seed=seed, scheme=note))
    # extra: any B / REPS lines in the archived files whose B is 'see file'
    inv = pd.DataFrame(out)
    for i, r in inv.iterrows():
        if r.B == "see file" and r.found:
            txt = (ROOT / r.file).read_text()
            mm = re.findall(r"^\s*(?:REPS|B|N_BOOT|N_BOOTSTRAP|BOOT|N_REPS|n_boot)\s*=\s*([0-9_]+)", txt, re.M)
            mm += re.findall(r"(?:reps|n_boot|n_bootstrap|B)\s*=\s*([0-9_]{3,})", txt)
            inv.at[i, "B"] = ",".join(sorted(set(x.replace("_", "") for x in mm))) or "not found in file"
    return inv


def main():
    log(f"E14 A13 tie rule {datetime.now(timezone.utc).isoformat()}")
    rows, drows, checks = [], [], []
    section_e1(rows, drows, checks); log("E1 done")
    section_e2(rows, checks); log("E2 done")
    section_e3(rows, checks); log("E3 done")
    section_e12(rows); log("E12 done")
    section_e7(rows, drows, checks); log("E7 done")
    R, D = pd.DataFrame(rows), pd.DataFrame(drows)
    for a_, d_ in (("avg_half", "D_half"), ("avg_err", "D_err")):   # E7: averaged accuracy is the D column
        for suf in ("", "_lo", "_hi"):
            R.loc[R.section == "E7", a_ + suf] = R.loc[R.section == "E7", d_ + suf]
    R.to_csv(OUT / "gain_tie_rules.csv", index=False); D.to_csv(OUT / "deltas_tie_rules.csv", index=False)
    C = pd.DataFrame(checks, columns=["section", "abs_dev"])
    log("\n== checks against the reported analyses (|deviation| in pp; Holm p as probability)")
    log(C.groupby("section").abs_dev.agg(["count", "max"]).to_string())
    bad = C.groupby("section").abs_dev.max()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 600); pd.set_option("display.max_columns", 40)
    cols = ["section", "scope", "model", "arm", "parser", "n_pairs", "ties", "missing", "avg_half", "avg_err", "rc",
            "gain_half", "gain_half_lo", "gain_half_hi", "gain_err", "gain_err_lo", "gain_err_hi", "gain_half_ties_only_point"]
    m = R[R.language.isin(["equal_weight_mean", "all"])]
    log("\n== gains (pp), equal-weight language mean; half = undecided 0.5 (primary), err = undecided as error")
    log(m[m.section != "E7"][cols].round(2).to_string(index=False))
    e7 = m[(m.section == "E7") & (m.arm == BASE)]
    log("\n-- E7 baseline condition")
    log(e7[cols].round(2).to_string(index=False))
    e7r = m[m.section == "E7"].groupby(["model", "parser"]).agg(
        ties_min=("ties", "min"), ties_max=("ties", "max"), gain_half_min=("gain_half", "min"), gain_half_max=("gain_half", "max"),
        gain_err_min=("gain_err", "min"), gain_err_max=("gain_err", "max"), D_half_min=("D_half", "min"), D_half_max=("D_half", "max"),
        D_err_min=("D_err", "min"), D_err_max=("D_err", "max"))
    log("\n-- E7 range over the 17 conditions"); log(e7r.round(2).to_string())
    a = m[(m.section == "E1") & (m.scope == "full") & (m.model == "Qwen2.5-VL-7B") & (m.arm == "archive")].iloc[0]
    log(f"\nanchor: Qwen2.5 E1 full, archive image arm: gain ties-as-errors {a.gain_err:.2f}, ties 0.5 {a.gain_half:.2f} "
        f"(protocol: 2.83 vs 4.17); ties {a.ties}, missing {a.missing}")
    # E7 Holm conclusions under both D rules
    dd = D[(D.section == "E7") & D.metric.isin(["D_half", "D_err"])]
    sig = dd.assign(sig=dd.holm_p < 0.05).pivot_table(index=["model", "parser", "language", "contrast"], columns="metric",
                                                      values="sig", aggfunc="first")
    diff = sig[sig.D_half != sig.D_err]
    log(f"\n-- E7 D deltas vs baseline, Holm p < 0.05: D_half {int(sig.D_half.sum())}, D_err {int(sig.D_err.sum())} of "
        f"{len(sig)} cells; cells whose Holm conclusion differs between rules: {len(diff)}")
    if len(diff):
        log(diff.to_string())
    log("\n-- E1 image - text deltas, equal-weight mean (pp)")
    e1d = D[(D.section == "E1") & (D.language == "equal_weight_mean")]
    log(e1d.pivot_table(index=["scope", "model", "contrast"], columns="metric", values="delta_pp").round(2).to_string())
    inv = inventory(); inv.to_csv(OUT / "bootstrap_inventory.csv", index=False)
    log("\n== bootstrap inventory (B, seed per section, found in code)")
    log(inv[["section", "found", "lines", "B", "seed", "scheme"]].to_string(index=False))
    ok = all(bad[s] < (1e-6 if s != "E1" and s != "E1 deltas" else 1e-3) for s in bad.index)
    log(f"\nchecks within tolerance: {ok}")
    (OUT / "validation.log").write_text("\n".join(LOG) + ("\nE14_A13_OK\n" if ok else "\nE14_A13_CHECK_DEVIATION\n"))
    print("E14_A13_OK" if ok else "E14_A13_CHECK_DEVIATION")


if __name__ == "__main__":
    main()
