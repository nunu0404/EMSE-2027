#!/usr/bin/env python3
"""E14 A07: RQ1 same-environment image arm (primary) and mechanism of the averaging advantage (exploratory).

1  Primary image arm: E1's already-computed image-minus-text contrasts with the same-environment re-run as the
   image arm (archive kept as check); reused from E1_text_vs_image/results_dornfix/paired_deltas_ci.csv.
2  Order-averaged accuracy by format under both existing text templates: E1 (8,809 pairs; text template of E1)
   and E2 (883 pairs; P0 and P0+ source route, label placement first=A as in RQ1; first=B listed).
3  Margin decomposition: b = shared first-position part, c = content part (E1: b = (m_AB + m_BA)/2,
   c = (m_AB - m_BA)/2; E2 first=A: b = (m_XY,A - m_YX,B)/2, c = (m_XY,A + m_YX,B)/2). |b| vs |c| on text and
   images, and the accuracy of sign(c) within |b| terciles.
4  Image advantage (D_image - D_text) split by whether the shorter-mean-line cue is right (exploratory).
Bootstrap: E1 draws for E1 rows, E2 draws for E2 rows (10,000, seed 20261216). Ties / missing margins in sign(c)
count as errors (source rule of E1 and E2). Outputs: analysis/A07/*.csv, validation.log (marker E14_A07_OK).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a04_a07_common as C  # noqa: E402

OUT = C.RUN / "analysis/A07"
OUT.mkdir(parents=True, exist_ok=True)
log = C.Log()
E1_ARMS = {"text": "text", "image_rerun": "image", "image_archive": "image"}
E2_NAMES = {"qwen": "qwen", "gemma4": "gemma4", "qwen3": "qwen3", "gemma": "gemma", "internvl3_5": "internvl3_5"}


def eqw(vals: np.ndarray, lang: np.ndarray, W: dict):
    res = {}
    for l in C.LANGS:
        v = vals[lang == l]
        pt, bt = C.wmean(v, W[l])
        res[l] = (pt, bt, int((~np.isnan(v)).sum()))
    res["equal_weight_mean"] = (float(np.mean([res[l][0] for l in C.LANGS])), np.mean([res[l][1] for l in C.LANGS], 0),
                                sum(res[l][2] for l in C.LANGS))
    return res


def rows_from(res, scale=100.0, **keys):
    out = []
    for l, (pt, bt, n) in res.items():
        lo, hi = C.ci(scale * bt)
        out.append(dict(**keys, language=l, n=n, estimate=scale * pt, lo=lo, hi=hi))
    return out


def diff(r1, r2):
    return {l: (r1[l][0] - r2[l][0], r1[l][1] - r2[l][1], min(r1[l][2], r2[l][2])) for l in r1}


def cue_short(cues, a, b):
    va, vb = cues.loc[a, "mean_nonempty_line_length"].to_numpy(), cues.loc[b, "mean_nonempty_line_length"].to_numpy()
    return np.where(va < vb, a, np.where(va > vb, b, None))


# ------------------------------------------------------------------ data
def e1_data(cues):
    P = pd.read_csv(C.E1 / "results_dornfix/paired.csv", low_memory=False)
    assert (P.scope == "full").all() and len(P) == 5 * 8809
    P["cue_short"] = cue_short(cues, P.snippet_i.to_numpy(), P.snippet_j.to_numpy())
    units = {}
    for m in C.JUDGES:
        d = P[P.model_key == m].reset_index(drop=True)
        for arm in E1_ARMS:
            c = d[f"{arm}_content_margin_c"].to_numpy(float)
            b = d[f"{arm}_position_margin_b"].to_numpy(float)
            pref_i = (d.human_preference == d.snippet_i).to_numpy()
            units[(m, "E1", arm)] = dict(lang=d.language.to_numpy(), b=b, c=c,
                                         avg_correct=d[f"{arm}_avg_correct"].astype(float).to_numpy(),
                                         chk_correct=np.where(c > 0, pref_i, np.where(c < 0, ~pref_i, False)).astype(float),
                                         cue_defined=d.cue_short.notna().to_numpy(),
                                         cue_right=(d.cue_short == d.human_preference).to_numpy(),
                                         pair=d.protocol_pair_id.to_numpy())
            assert (units[(m, "E1", arm)]["avg_correct"] == units[(m, "E1", arm)]["chk_correct"]).all()
    design = P[P.model_key == "qwen"][["protocol_pair_id", "language", "cluster_i", "cluster_j"]].reset_index(drop=True)
    return P, units, design


def e2_data(cues, clus):
    units, designs = {}, {}
    for prompt, run in C.E2_RUNS.items():
        pl = pd.read_csv(run / "analysis_dornfix/pair_level.csv")
        first = None
        for m in E2_NAMES:
            d = pl[pl.model == m].reset_index(drop=True)
            assert len(d) == 883
            if first is None:
                first = d[["pair", "language", "X", "Y"]].copy()
            assert (d.pair.to_numpy() == first.pair.to_numpy()).all()
            hp_x = (d.human_preference == d.X).to_numpy()
            short = cue_short(cues, d.X.to_numpy(), d.Y.to_numpy())
            for route, fmt in (("image", "image"), ("source", "text")):
                for placement, (c1, c2) in (("first=A", ("XY_A", "YX_B")), ("first=B", ("XY_B", "YX_A"))):
                    m1 = d[f"{route}_{c1}_marginX"].to_numpy(float)   # X first
                    m2 = d[f"{route}_{c2}_marginX"].to_numpy(float)   # X second
                    c = (m1 + m2) / 2
                    b = (m1 - m2) / 2
                    corr = (np.isfinite(c) & (c != 0) & ((c > 0) == hp_x)).astype(float)
                    units[(m, f"E2_{prompt}", f"{fmt}[{placement}]")] = dict(
                        lang=d.language.to_numpy(), b=b, c=c, avg_correct=corr,
                        cue_defined=pd.notna(short), cue_right=(short == d.human_preference.to_numpy()), pair=d.pair.to_numpy())
        first["cX"] = clus[first.X].to_numpy(); first["cY"] = clus[first.Y].to_numpy()
        designs[prompt] = first
    assert (designs["P0"].pair.to_numpy() == designs["P0+"].pair.to_numpy()).all()
    return units, designs["P0"]


# ------------------------------------------------------------------ analyses
def section1():
    d = pd.read_csv(C.E1 / "results_dornfix/paired_deltas_ci.csv")
    d = d[d.scope == "full"].copy()
    d["arm_role"] = np.where(d.image_arm == "image", "primary_same_environment_rerun", "check_archive")
    d["judge"] = d.model_key.map(C.JUDGES)
    cols = ["arm_role", "image_arm", "judge", "model_key", "language", "metric", "image_minus_text_pp", "ci95_lo", "ci95_hi",
            "bootstrap_p_two_sided", "primary_comparison", "holm_p"]
    d[cols].to_csv(OUT / "rq1_image_minus_text_by_arm.csv", index=False)
    x = d[(d.metric == "rejection") & (d.language == "equal_weight_mean")]
    log("== RQ1 rejection, image minus text (pp), equal-weight mean; reused from E1 results_dornfix (lenient parser = E1 primary)")
    log(x.pivot_table(index="judge", columns="arm_role", values="image_minus_text_pp").reindex(
        [C.JUDGES[k] for k in ("qwen", "qwen3", "gemma", "gemma4", "internvl3_5")]).round(2).to_string())
    log(x[x.image_arm == "image"][["judge", "image_minus_text_pp", "ci95_lo", "ci95_hi", "holm_p"]].round(3).to_string(index=False))
    for metric in ("average_accuracy", "conditional_accuracy", "yield"):
        y = d[(d.metric == metric) & (d.language == "equal_weight_mean")]
        log(f"-- {metric}, image minus text (pp)")
        log(y.pivot_table(index="judge", columns="arm_role", values="image_minus_text_pp").round(2).to_string())


def section2(units, W1, W2):
    rows, drows = [], []
    met = pd.read_csv(C.E1 / "results_dornfix/metrics_by_model_language.csv")
    met = met[met.scope == "full"]
    for m, name in C.JUDGES.items():
        # E1: reuse E1's own levels and intervals; recompute here as a check
        for arm, inp in (("text", "text"), ("image_rerun", "image"), ("image_archive", "archive")):
            u = units[(m, "E1", arm)]
            r = eqw(u["avg_correct"], u["lang"], W1)
            for l in C.LANGS + ["equal_weight_mean"]:
                e = met[(met.model_key == m) & (met.input == inp) & (met.language == l)].iloc[0]
                assert abs(100 * r[l][0] - e.average_accuracy_pct) < 1e-9
                lo, hi = C.ci(100 * r[l][1])
                assert abs(lo - e.average_accuracy_ci_lo) < 1e-3 or C.SMOKE
                rows.append(dict(source="E1", text_template="E1 (code blocks before the output instruction)", judge=name,
                                 input=arm, language=l, n=r[l][2], average_accuracy_pct=e.average_accuracy_pct,
                                 lo=e.average_accuracy_ci_lo, hi=e.average_accuracy_ci_hi, origin="reused E1 metrics_by_model_language.csv"))
        for arm in ("image_rerun", "image_archive"):
            dd = diff(eqw(units[(m, "E1", arm)]["avg_correct"], units[(m, "E1", arm)]["lang"], W1),
                      eqw(units[(m, "E1", "text")]["avg_correct"], units[(m, "E1", "text")]["lang"], W1))
            for r in rows_from(dd, source="E1", prompt="E1", judge=name, comparison=f"{arm} - text", placement="first=A"):
                drows.append(r)
        # E2
        for prompt in ("P0", "P0+"):
            summ = pd.read_csv(C.E2_RUNS[prompt] / "analysis_dornfix/summary.csv")
            for placement in ("first=A", "first=B"):
                res = {}
                for fmt, route in (("image", "image"), ("text", "source")):
                    u = units[(m, f"E2_{prompt}", f"{fmt}[{placement}]")]
                    r = eqw(u["avg_correct"], u["lang"], W2)
                    res[fmt] = r
                    for l in C.LANGS + ["equal_weight_mean"]:
                        s = summ[(summ.model == m) & (summ.route == route) & (summ.metric == f"logit_average_accuracy_over_N[{placement}]")
                                 & (summ.language == ("all" if l == "equal_weight_mean" else l))].iloc[0]
                        assert abs(100 * r[l][0] - s.estimate) < 1e-9
                        lo, hi = C.ci(100 * r[l][1])
                        assert C.SMOKE or (abs(lo - s.ci95_lo) < 1e-6 and abs(hi - s.ci95_hi) < 1e-6)
                        rows.append(dict(source="E2", text_template=f"E2 {prompt} source route (instruction before the code)",
                                         judge=name, input=f"{'source_text' if fmt == 'text' else 'image'}[{placement}]", language=l,
                                         n=r[l][2], average_accuracy_pct=s.estimate, lo=s.ci95_lo, hi=s.ci95_hi,
                                         origin="reused E2 analysis_dornfix/summary.csv"))
                for r in rows_from(diff(res["image"], res["text"]), source="E2", prompt=prompt, judge=name,
                                   comparison="image - source_text", placement=placement):
                    drows.append(r)
    lv = pd.DataFrame(rows); dv = pd.DataFrame(drows).rename(columns={"estimate": "image_minus_text_pp"})
    lv.to_csv(OUT / "averaged_accuracy_by_format.csv", index=False)
    dv.to_csv(OUT / "averaged_accuracy_image_minus_text.csv", index=False)
    log("\n== order-averaged accuracy (%), equal-weight mean, by format and text template (E2: first=A)")
    x = lv[(lv.language == "equal_weight_mean") & ~lv.input.str.contains("first=B")]
    x = x.assign(col=x.source + ":" + x.input.str.replace("[first=A]", "", regex=False) + ":" + x.text_template.str.extract(r"(P0\+?|E1)")[0])
    log(x.pivot_table(index="judge", columns="col", values="average_accuracy_pct").round(1).to_string())
    log("\n== image minus text, order-averaged accuracy (pp), equal-weight mean [95% CI]")
    y = dv[(dv.language == "equal_weight_mean")]
    log(y[["judge", "prompt", "comparison", "placement", "image_minus_text_pp", "lo", "hi"]].round(2).to_string(index=False))
    return lv, dv


def section3(units, W):
    rows, srows = [], []
    for key, u in units.items():
        m, src, inp = key
        if src.startswith("E2") and "first=B" in inp:
            continue
        Wk = W[src]
        b, c, lang = u["b"], u["c"], u["lang"]
        ok = np.isfinite(b) & np.isfinite(c)
        ab, ac = np.where(ok, np.abs(b), np.nan), np.where(ok, np.abs(c), np.nan)
        rb, rc = eqw(ab, lang, Wk), eqw(ac, lang, Wk)
        share = eqw(np.where(ok, (np.abs(b) > np.abs(c)).astype(float), np.nan), lang, Wk)
        for l in C.LANGS + ["equal_weight_mean"]:
            lm = lang == l if l in C.LANGS else np.ones(len(lang), bool)
            ratio_bt = rb[l][1] / rc[l][1]
            rows.append(dict(judge=C.JUDGES[m], source=src, input=inp, language=l, n_pairs_with_margins=int((ok & lm).sum()),
                             n_missing_margin=int((~ok & lm).sum()),
                             mean_abs_b=rb[l][0], mean_abs_b_lo=C.ci(rb[l][1])[0], mean_abs_b_hi=C.ci(rb[l][1])[1],
                             mean_abs_c=rc[l][0], mean_abs_c_lo=C.ci(rc[l][1])[0], mean_abs_c_hi=C.ci(rc[l][1])[1],
                             ratio_mean_abs_b_over_c=rb[l][0] / rc[l][0], ratio_lo=C.ci(ratio_bt)[0], ratio_hi=C.ci(ratio_bt)[1],
                             median_abs_b=float(np.nanmedian(ab[lm])) if l in C.LANGS else np.nan,
                             median_abs_c=float(np.nanmedian(ac[lm])) if l in C.LANGS else np.nan,
                             share_abs_b_gt_abs_c_pct=100 * share[l][0], share_lo=C.ci(100 * share[l][1])[0],
                             share_hi=C.ci(100 * share[l][1])[1],
                             share_abs_b_eq_abs_c_pct=100 * float(np.mean((np.abs(b) == np.abs(c))[ok & lm]))))
        # sign(c) accuracy within |b| terciles (cut points per language; ties at a cut go to the lower stratum)
        strat = np.full(len(b), np.nan)
        cuts = {}
        for l in C.LANGS:
            lm = (lang == l) & np.isfinite(b)
            q1, q2 = np.quantile(np.abs(b[lm]), [1 / 3, 2 / 3])
            cuts[l] = (q1, q2)
            ab_l = np.abs(b)
            strat[lm] = np.where(ab_l[lm] <= q1, 0, np.where(ab_l[lm] <= q2, 1, 2))
        res = {}
        for k, sname in enumerate(["low", "mid", "high"]):
            v = np.where(strat == k, u["avg_correct"], np.nan)
            res[sname] = eqw(v, lang, Wk)
            for l, (pt, bt, n) in res[sname].items():
                lo, hi = C.ci(100 * bt)
                srows.append(dict(judge=C.JUDGES[m], source=src, input=inp, abs_b_stratum=sname, language=l, n=n,
                                  sign_c_accuracy_pct=100 * pt, lo=lo, hi=hi,
                                  cut_low=cuts[l][0] if l in C.LANGS else np.nan, cut_high=cuts[l][1] if l in C.LANGS else np.nan))
        dd = diff(res["high"], res["low"])
        for l, (pt, bt, n) in dd.items():
            lo, hi = C.ci(100 * bt)
            srows.append(dict(judge=C.JUDGES[m], source=src, input=inp, abs_b_stratum="high_minus_low", language=l, n=np.nan,
                              sign_c_accuracy_pct=100 * pt, lo=lo, hi=hi))
    bc = pd.DataFrame(rows); st = pd.DataFrame(srows)
    bc.to_csv(OUT / "margin_b_vs_c.csv", index=False)
    st.to_csv(OUT / "sign_c_accuracy_by_abs_b_tercile.csv", index=False)
    log("\n== |b| (shared first-position part) vs |c| (content part), equal-weight mean; E2 = placement first=A")
    x = bc[bc.language == "equal_weight_mean"]
    log(x[["judge", "source", "input", "mean_abs_b", "mean_abs_c", "ratio_mean_abs_b_over_c", "ratio_lo", "ratio_hi",
           "share_abs_b_gt_abs_c_pct", "share_lo", "share_hi"]].round(3).to_string(index=False))
    log("\n== accuracy of sign(c) (%) within |b| terciles, equal-weight mean")
    y = st[st.language == "equal_weight_mean"]
    log(y.pivot_table(index=["judge", "source", "input"], columns="abs_b_stratum", values="sign_c_accuracy_pct")
        [["low", "mid", "high", "high_minus_low"]].round(1).to_string())
    return bc, st


def section4(units, W):
    rows = []
    pairs_ = [("E1", "image_rerun", "text"), ("E1", "image_archive", "text"),
              ("E2_P0", "image[first=A]", "text[first=A]"), ("E2_P0+", "image[first=A]", "text[first=A]")]
    for m, name in C.JUDGES.items():
        for src, img, txt in pairs_:
            ui, ut = units[(m, src, img)], units[(m, src, txt)]
            assert (ui["pair"] == ut["pair"]).all()
            res = {}
            for cond in ("cue_right", "cue_wrong"):
                mask = ui["cue_defined"] & (ui["cue_right"] if cond == "cue_right" else ~ui["cue_right"])
                ri = eqw(np.where(mask, ui["avg_correct"], np.nan), ui["lang"], W[src])
                rt = eqw(np.where(mask, ut["avg_correct"], np.nan), ui["lang"], W[src])
                res[cond] = (ri, rt, diff(ri, rt))
            inter = diff(res["cue_right"][2], res["cue_wrong"][2])
            for l in C.LANGS + ["equal_weight_mean"]:
                row = dict(judge=name, source=src, image_input=img, text_input=txt, language=l)
                for cond in ("cue_right", "cue_wrong"):
                    ri, rt, dd = res[cond]
                    row[f"n_{cond}"] = ri[l][2]
                    row[f"D_image_{cond}_pct"] = 100 * ri[l][0]
                    row[f"D_text_{cond}_pct"] = 100 * rt[l][0]
                    row[f"image_minus_text_{cond}_pp"] = 100 * dd[l][0]
                    row[f"image_minus_text_{cond}_lo"], row[f"image_minus_text_{cond}_hi"] = C.ci(100 * dd[l][1])
                row["difference_right_minus_wrong_pp"] = 100 * inter[l][0]
                row["difference_lo"], row["difference_hi"] = C.ci(100 * inter[l][1])
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "image_advantage_by_cue.csv", index=False)
    log("\n== EXPLORATORY: image minus text order-averaged accuracy (pp) split by whether the shorter-mean-line cue is right; equal-weight mean")
    x = out[out.language == "equal_weight_mean"]
    log(x[["judge", "source", "image_input", "n_cue_right", "image_minus_text_cue_right_pp", "image_minus_text_cue_right_lo",
           "image_minus_text_cue_right_hi", "n_cue_wrong", "image_minus_text_cue_wrong_pp", "image_minus_text_cue_wrong_lo",
           "image_minus_text_cue_wrong_hi", "difference_right_minus_wrong_pp", "difference_lo", "difference_hi"]].round(2).to_string(index=False))
    return out


def main():
    t0 = time.time()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    cues = C.snippet_table()
    clus = C.snippet_clusters()
    section1()
    P, u1, design1 = e1_data(cues)
    u2, design2 = e2_data(cues, clus)
    W1 = C.weights_e1(design1)
    W2 = C.weights_e2(design2.assign(language=design2.language))
    log(f"\nbootstrap weights ready ({time.time() - t0:.0f}s): E1 {[W1[l].shape for l in C.LANGS]}, E2 {[W2[l].shape for l in C.LANGS]}")
    units = {**u1, **u2}
    section2(units, W1, W2)
    Wsrc = {"E1": W1, "E2_P0": W2, "E2_P0+": W2}
    section3(units, Wsrc)
    section4(units, Wsrc)
    log(f"\nruntime {time.time() - t0:.0f}s")
    log.write(OUT / "validation.log", "E14_A07_OK")
    print("E14_A07_OK")


if __name__ == "__main__":
    main()
