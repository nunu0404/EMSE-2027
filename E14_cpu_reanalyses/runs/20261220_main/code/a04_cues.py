#!/usr/bin/env python3
"""E14 A04: zero-training cue references (exploratory / post hoc).

Part 1  five one-cue rules + a layout-only forest added to the E8 tables (full coverage, matched coverage, curves),
        with the E8 matched-coverage code path and the E8 bootstrap (same pairs, labels, seed, B, weights).
Part 2  judge behaviour against the mean non-empty line-length cue on the E1 pairs (8,809; text, same-environment
        image re-run = primary image arm, archived image = check): shorter-line pick rate, accuracy split by whether
        the cue is right, accepted choices that follow the cue when it conflicts with the ratings, logistic model of
        the averaged choice on the line-length difference and the human z difference.
Part 3  RQ3a frame: zero-shot judge vs one-cue rule vs supervised forest.
Outputs: analysis/A04/*.csv, validation.log (marker E14_A04_OK). Benchmark code is read to compute features only;
no code text is written.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a04_a07_common as C  # noqa: E402

OUT = C.RUN / "analysis/A04"
OUT.mkdir(parents=True, exist_ok=True)
log = C.Log()
BASES = ["multilayer_perceptron", "svr", "voting_lr_nb_rf"]
BEST = {"java": "multilayer_perceptron", "python": "voting_lr_nb_rf", "cuda": "svr"}
FOREST = "layout_forest"
REFS = C.CUES + [FOREST]


# ============================================================ inputs (E8 dornfix path, corrected labels)
def load_e8_inputs():
    pairs = pd.read_csv(C.LABEL_DIR / "rq1_pairs_9000_seed42.csv").set_index("protocol_pair_id")
    pl = pd.concat([pd.read_csv(C.PKG / f"results/rq1_viability/pair_level/{f}") for f in
                    ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv")])
    pl = pl[pl.model_key.isin(C.JUDGES)].copy()
    pl["content_margin"] = pl["content_margin"].where(pl["content_margin"].notna(), pl["content_margin_c"])
    pl = pl[pl.pair_id.isin(pairs.index)].copy()
    assert pl.groupby("model_key").size().eq(len(pairs)).all() and len(pairs) == 8809
    lab = pairs.loc[pl.pair_id]
    pref_i = lab.human_preference.to_numpy() == lab.snippet_i.to_numpy()
    c, s = pl.content_margin.to_numpy(), pl.model_sign.to_numpy()
    valid_ = pl.valid.astype(bool).to_numpy()
    pl["debiased_correct"] = np.where(c > 0, pref_i, np.where(c < 0, ~pref_i, False))
    pl["correct"] = valid_ & np.where(s > 0, pref_i, np.where(s < 0, ~pref_i, False))
    b = pd.read_csv(FB_CANON)
    b["language"] = b.language.str.lower()
    r = pd.read_csv(C.REFIT)
    r = r[r.model.isin(BASES)].rename(columns={"score_i": "predicted_score_i", "score_j": "predicted_score_j"})
    r = r.assign(language="java")
    b = pd.concat([b[b.language != "java"], r[["model", "language", "protocol_pair_id", "snippet_i", "snippet_j",
                                               "predicted_score_i", "predicted_score_j"]]], ignore_index=True)
    b = b[b.protocol_pair_id.isin(pairs.index)].copy()
    lb = pairs.loc[b.protocol_pair_id]
    assert (lb.snippet_i.to_numpy() == b.snippet_i.to_numpy()).all()
    bp_i = lb.human_preference.to_numpy() == lb.snippet_i.to_numpy()
    si, sj = b.predicted_score_i.to_numpy(), b.predicted_score_j.to_numpy()
    b["is_correct"] = np.where(si > sj, bp_i, np.where(si < sj, ~bp_i, False))
    return pairs, pl, b


FB_CANON = C.FB / "java/ml_replication/canonical_pairwise_predictions.csv"


# ============================================================ layout-only forest (two-endpoint exclusion)
def layout_forest(pairs: pd.DataFrame, clus: pd.Series) -> pd.DataFrame:
    """Archived forest specification (E3 refit: median imputer + RandomForestRegressor(300, min_samples_leaf=2,
    random_state=42)), restricted to the 10 layout features, target = within-dataset human z (Java: corrected
    Dorn-Java targets), archived 5-fold snippet folds. Two-endpoint exclusion: a pair whose endpoints lie in folds
    f_i and f_j is scored by a forest trained on the snippets of all other folds (neither endpoint, nor any
    whitespace-identical copy of either, is in its training set)."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    import sklearn
    target = "human_score_z_within_dataset"
    corr = pd.read_csv(C.LABEL_DIR / "snippets_552_with_human_ratings.csv",
                       usecols=["rq0_id", target]).set_index("rq0_id")[target]
    # Java training table (pooled 313) with corrected targets
    ds = pd.read_csv(C.FB / "java/pooled_313_processed.csv", usecols=["rq0_id", "dataset_name", target])
    feats = pd.read_csv(C.FB / "java/features_313.csv")
    java = ds.merge(feats, on=["rq0_id", "dataset_name"], how="inner")
    dorn = java.dataset_name.eq("Dorn")
    assert int(dorn.sum()) == 90 and len(java) == 313
    assert np.allclose(java.loc[~dorn, target].to_numpy(float), corr.reindex(java.loc[~dorn, "rq0_id"]).to_numpy(float), atol=1e-12)
    java[target] = corr.reindex(java.rq0_id).to_numpy(float)
    java["language"] = "java"
    sp = pd.read_csv(C.FB / "java/split_assignments.csv")
    sp = sp[(sp.split_type == "pooled_stratified_5fold") & (sp.seed == 42) & (sp.role == "test")]
    jfold = sp.set_index("rq0_id").fold
    assert jfold.index.is_unique and len(jfold) == 313
    # Python / CUDA training table and folds (as the archived forest)
    snippets = pd.read_csv(C.FB / "python_cuda/snippets_python_cuda_ocr_run_order.csv",
                           usecols=["rq0_id", "dataset_name", "language", target])
    sf = pd.read_csv(C.FB / "python_cuda/source_features_27.csv").rename(columns={"snippet_uid": "rq0_id"})
    pc = snippets.merge(sf, on=["rq0_id", "dataset_name", "language"], validate="one_to_one")
    assert np.allclose(pc[target].to_numpy(float), corr.reindex(pc.rq0_id).to_numpy(float), atol=1e-12)
    oof = pd.read_csv(C.FB / "python_cuda/oof_predictions.csv")
    oof = oof[oof.model.eq("linear_regression")]
    pfold = oof.set_index("snippet_uid").fold
    fold = pd.concat([jfold, pfold])
    table = pd.concat([java, pc], ignore_index=True).set_index("rq0_id")
    rows, fits = [], []
    for lang in C.LANGS:
        tl = table[table.language == lang]
        fl = fold.reindex(tl.index)
        assert fl.notna().all()
        d = pairs[pairs.language == lang]
        fi, fj = fl[d.snippet_i].to_numpy(), fl[d.snippet_j].to_numpy()
        for a in sorted(fl.unique()):
            for bb in sorted(fl.unique()):
                if bb < a:
                    continue
                m = ((fi == a) & (fj == bb)) | ((fi == bb) & (fj == a))
                if not m.any():
                    continue
                train = tl[~fl.isin([a, bb])]
                held = set(tl.index[fl.isin([a, bb])])
                # leakage: no endpoint and no whitespace-identical copy of an endpoint in training
                ends = set(d.snippet_i[m]) | set(d.snippet_j[m])
                assert not (ends & set(train.index))
                assert not (set(clus.reindex(list(ends))) & set(clus.reindex(train.index).dropna()))
                model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                                  ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=4,
                                                                  min_samples_leaf=2))])
                model.fit(train[C.LAYOUT_FEATURES], train[target].astype(float))
                ids = sorted(ends)
                pred = pd.Series(model.predict(tl.loc[ids, C.LAYOUT_FEATURES]), index=ids)
                sub = d[m]
                for pid, si_, sj_ in zip(sub.index, sub.snippet_i, sub.snippet_j):
                    rows.append(dict(protocol_pair_id=pid, language=lang, fold_i=int(fl[si_]), fold_j=int(fl[sj_]),
                                     train_folds_excluded=f"{a}+{bb}" if a != bb else f"{a}",
                                     n_train=len(train), score_i=float(pred[si_]), score_j=float(pred[sj_])))
                fits.append(dict(language=lang, excluded_folds=f"{a}+{bb}" if a != bb else f"{a}",
                                 n_train=len(train), n_pairs_scored=int(m.sum()), n_held_out_snippets=len(held)))
    out = pd.DataFrame(rows).set_index("protocol_pair_id").loc[pairs.index]
    assert len(out) == len(pairs)
    pd.DataFrame(fits).to_csv(OUT / "layout_forest_fits.csv", index=False)
    log(f"layout forest: {len(fits)} fits (sklearn {sklearn.__version__}); features {C.LAYOUT_FEATURES}")
    return out


# ============================================================ part 1: E8 tables with cue references
def part1(pairs, pl, b, cues, forest):
    clus = C.snippet_clusters()
    W = C.weights_e8(pairs, clus)
    pref_i_all = (pairs.human_preference == pairs.snippet_i).to_numpy()
    refs = {}            # ref -> (correct float array over all pairs, confidence, pick, tie)
    for cue in C.CUES:
        vi, vj = cues.loc[pairs.snippet_i, cue].to_numpy(), cues.loc[pairs.snippet_j, cue].to_numpy()
        pick, cor, conf = C.cue_decision(vi, vj, pref_i_all)
        refs[cue] = (cor.astype(float), conf, pick, (pick == 0), np.abs(vi - vj))
    si, sj = forest.score_i.to_numpy(), forest.score_j.to_numpy()
    fpick = np.sign(si - sj)
    fcor = np.where(fpick > 0, pref_i_all, np.where(fpick < 0, ~pref_i_all, False)).astype(float)
    refs[FOREST] = (fcor, np.abs(si - sj), fpick, fpick == 0, np.abs(si - sj))
    for m in BASES:
        d = b[b.model == m].set_index("protocol_pair_id").loc[pairs.index]
        g = (d.predicted_score_i - d.predicted_score_j).to_numpy()
        refs[m] = (d.is_correct.astype(float).to_numpy(), np.abs(g), np.sign(g), g == 0, np.abs(g))
    lang_arr = pairs.language.to_numpy()
    LI = {l: np.where(lang_arr == l)[0] for l in C.LANGS}
    ratio = lambda Wl, num, den: (Wl @ num) / (Wl @ den)

    # ---- full coverage (all pairs) for every reference
    full_rows = []
    for ref, (cor, conf, pick, tie, _) in refs.items():
        pts, bts, halfs = [], [], []
        for l in C.LANGS:
            ix = LI[l]
            x = cor[ix]
            half = x + 0.5 * tie[ix]
            bt = ratio(W[l], x, np.ones(len(ix)))
            lo, hi = C.ci(100 * bt)
            full_rows.append(dict(reference=ref, kind=kind_of(ref), language=l, n=len(ix), correct=int(x.sum()),
                                  ties=int(tie[ix].sum()), accuracy_pct=100 * x.mean(), lo=lo, hi=hi,
                                  accuracy_ties_half_pct=100 * half.mean()))
            pts.append(x.mean()); bts.append(bt); halfs.append(half.mean())
        lo, hi = C.ci(100 * np.mean(bts, 0))
        full_rows.append(dict(reference=ref, kind=kind_of(ref), language="equal_weight_mean", n=len(cor),
                              correct=int(cor.sum()), ties=int(tie.sum()), accuracy_pct=100 * np.mean(pts), lo=lo, hi=hi,
                              accuracy_ties_half_pct=100 * np.mean(halfs)))
        full_rows.append(dict(reference=ref, kind=kind_of(ref), language="pooled", n=len(cor), correct=int(cor.sum()),
                              ties=int(tie.sum()), accuracy_pct=100 * cor.mean(), lo=np.nan, hi=np.nan,
                              accuracy_ties_half_pct=100 * (cor + 0.5 * tie).mean()))
    full = pd.DataFrame(full_rows)
    full.to_csv(OUT / "cue_full_coverage.csv", index=False)

    # ---- accuracy-coverage curves (E8 incl rule), per language and equal-weight mean
    curve_rows = []
    for ref, (cor, conf, pick, tie, absdiff) in refs.items():
        confs = [("abs_log_ratio" if ref in C.CUES else "abs_score_gap", conf)]
        if ref in C.CUES:
            confs.append(("abs_difference_sensitivity", absdiff))
        for cname, cf in confs:
            for q in C.GRID:
                vals = []
                for l in C.LANGS:
                    ix = LI[l]
                    w = C.incl(cf[ix], q * len(ix))
                    a = 100 * (w @ cor[ix]) / w.sum()
                    vals.append(a)
                    curve_rows.append(dict(system=ref, kind=kind_of(ref), confidence=cname, language=l, coverage=q,
                                           accuracy_pct=a))
                curve_rows.append(dict(system=ref, kind=kind_of(ref), confidence=cname, language="equal_weight_mean",
                                       coverage=q, accuracy_pct=float(np.mean(vals))))
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(OUT / "cue_accuracy_coverage_curves.csv", index=False)

    # ---- matched coverage at each judge's strict coverage (E8 quantities a, b, D; c, d, e for each reference)
    rows_m, boot = [], {}
    for l in C.LANGS:
        ix = LI[l]; N = len(ix); Wl = W[l]; ids = pairs.index[ix]
        for j, name in C.JUDGES.items():
            d = pl[pl.model_key == j].set_index("pair_id").loc[ids]
            valid = d.valid.astype(bool).to_numpy(); corr = d.correct.astype(bool).to_numpy()
            Dc = d.debiased_correct.astype(float).to_numpy(); conf = d.content_margin.abs().fillna(-1).to_numpy()
            V = int(valid.sum()); E = (valid & corr).astype(float)
            wv = valid.astype(float); wc = C.incl(conf, V)
            a_pt, a_bt = E.sum() / V, ratio(Wl, E, wv)
            b_pt, b_bt = (wc @ Dc) / V, ratio(Wl, wc * Dc, wc)
            rep = ratio(Wl, Dc, np.ones(N))
            for qn, pt, bt in (("a_strict_accuracy_on_accepted", a_pt, a_bt), ("b_order_averaged_top_by_abs_c", b_pt, b_bt),
                               ("D_all_pairs", Dc.mean(), rep)):
                lo, hi = C.ci(100 * bt)
                rows_m.append(dict(judge=name, language=l, reference="", n=N, strict_valid=V,
                                   coverage_pct=100 * V / N if qn != "D_all_pairs" else 100.0, quantity=qn,
                                   value_pct=100 * pt, lo=lo, hi=hi))
            for ref in REFS + [BEST[l]]:
                cor, rconf = refs[ref][0][ix], refs[ref][1][ix]
                wb = C.incl(rconf, V)
                c_pt, c_bt = (wb @ cor) / V, ratio(Wl, wb * cor, wb)
                d_pt, d_bt = (wv @ cor) / V, ratio(Wl, wv * cor, wv)
                e_bt = ratio(Wl, cor, np.ones(N))
                key_ref = ref if ref in REFS else "reference_best"
                for qn, pt, bt in (("c_reference_top_by_confidence", c_pt, c_bt), ("d_reference_on_judge_accepted", d_pt, d_bt),
                                   ("e_reference_all_pairs", cor.mean(), e_bt)):
                    lo, hi = C.ci(100 * bt)
                    rows_m.append(dict(judge=name, language=l, reference=ref, n=N, strict_valid=V, coverage_pct=100 * V / N,
                                       quantity=qn, value_pct=100 * pt, lo=lo, hi=hi))
                boot[(name, l, "b_minus_c", key_ref)] = (b_pt - c_pt, b_bt - c_bt)
                boot[(name, l, "a_minus_c", key_ref)] = (a_pt - c_pt, a_bt - c_bt)
                boot[(name, l, "D_all_minus_reference_all", key_ref)] = (Dc.mean() - cor.mean(), rep - e_bt)
            # reference minus the per-language best baseline, both at this judge's coverage
            bc, bconf = refs[BEST[l]][0][ix], refs[BEST[l]][1][ix]
            wbb = C.incl(bconf, V)
            pb_pt, pb_bt = (wbb @ bc) / V, ratio(Wl, wbb * bc, wbb)
            for ref in REFS:
                cor, rconf = refs[ref][0][ix], refs[ref][1][ix]
                wb = C.incl(rconf, V)
                boot[(name, l, "reference_minus_reference_best_at_judge_coverage", ref)] = (
                    (wb @ cor) / V - pb_pt, ratio(Wl, wb * cor, wb) - pb_bt)
    levels = pd.DataFrame(rows_m)
    levels.to_csv(OUT / "cue_matched_coverage_levels.csv", index=False)
    rows_c = []
    keys = sorted({(j, c, r) for (j, l, c, r) in boot})
    for j, c, r in keys:
        parts = [boot[(j, l, c, r)] for l in C.LANGS]
        for l, (pt, bt) in zip(C.LANGS, parts):
            lo, hi = C.ci(100 * bt)
            rows_c.append(dict(judge=j, contrast=c, reference=r, language=l, diff_pp=100 * pt, lo=lo, hi=hi,
                               bootstrap_p=C.boot_p(bt)))
        pt = np.mean([p[0] for p in parts]); bt = np.mean([p[1] for p in parts], axis=0); lo, hi = C.ci(100 * bt)
        rows_c.append(dict(judge=j, contrast=c, reference=r, language="equal_weight_mean", diff_pp=100 * pt, lo=lo, hi=hi,
                           bootstrap_p=C.boot_p(bt)))
    con = pd.DataFrame(rows_c)
    con["holm_p_within_reference"] = np.nan
    for r in REFS + ["reference_best"]:
        fam = con[(con.contrast == "b_minus_c") & (con.reference == r) & (con.language != "equal_weight_mean")]
        assert len(fam) == 15
        h = C.holm({i: p for i, p in fam.bootstrap_p.items()})
        for i, v in h.items():
            con.loc[i, "holm_p_within_reference"] = v
    con.to_csv(OUT / "cue_matched_coverage_contrasts.csv", index=False)

    # ---- check against E8's own outputs: judge levels and the reference-best contrasts must be identical
    e8l = pd.read_csv(C.E8 / "analysis_dornfix/matched_coverage_levels.csv")
    e8c = pd.read_csv(C.E8 / "analysis_dornfix/matched_coverage_contrasts.csv")
    mine = levels[levels.reference == ""].set_index(["judge", "language", "quantity"])[["value_pct", "lo", "hi"]]
    theirs = e8l[e8l.baseline.isna()].set_index(["judge", "language", "quantity"])[["value_pct", "lo", "hi"]]
    dev_levels = float((mine - theirs.loc[mine.index]).abs().to_numpy().max())
    mc = con[(con.contrast == "b_minus_c") & (con.reference == "reference_best") & (con.language != "equal_weight_mean")]
    tc = e8c[(e8c.contrast == "b_minus_c") & e8c.is_reference_best & (e8c.language != "equal_weight_mean")]
    mm = mc.set_index(["judge", "language"])[["diff_pp", "lo", "hi", "bootstrap_p"]]
    tt = tc.set_index(["judge", "language"])[["diff_pp", "lo", "hi", "bootstrap_p"]].loc[mm.index]
    dev_con = float((mm - tt).abs().to_numpy().max())
    e8curve = pd.read_csv(C.E8 / "analysis_dornfix/accuracy_coverage_curves.csv")
    log(f"E8 reproduction: judge levels max |dev| {dev_levels:.2e}; reference-best b-c contrasts (incl. CI, p) max |dev| {dev_con:.2e}")
    assert C.SMOKE or (dev_levels < 1e-9 and dev_con < 1e-9)
    e8b = e8curve[e8curve.kind == "baseline"].set_index(["system", "language", "coverage"]).accuracy_pct
    mb = curves[curves.system.isin(BASES) & (curves.language != "equal_weight_mean")].set_index(["system", "language", "coverage"]).accuracy_pct
    dev_curve = float((mb - e8b.loc[mb.index]).abs().max())
    log(f"E8 reproduction: baseline curves max |dev| {dev_curve:.2e}")
    assert dev_curve < 1e-9

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    log("\n== full coverage accuracy (%), ties = errors (E8 baseline rule); ties_half = 0.5 credit")
    log(full.pivot_table(index="reference", columns="language", values="accuracy_pct").round(2).to_string())
    log(full[full.language == "equal_weight_mean"][["reference", "accuracy_pct", "lo", "hi", "ties", "accuracy_ties_half_pct"]].round(2).to_string(index=False))
    cv = curves[(curves.language == "equal_weight_mean") & curves.coverage.isin([0.25, 0.5, 0.75, 1.0])]
    log("\n== accuracy at coverage 25/50/75/100% (equal-weight language mean)")
    log(cv.pivot_table(index=["system", "confidence"], columns="coverage", values="accuracy_pct").round(2).to_string())
    log("\n== matched coverage: judge order-averaged top-V by |c| minus reference top-V (b - c), pp; equal-weight mean")
    x = con[(con.contrast == "b_minus_c") & (con.language == "equal_weight_mean")]
    log(x.pivot_table(index="judge", columns="reference", values="diff_pp").round(2).to_string())
    x = con[(con.contrast == "b_minus_c") & (con.language != "equal_weight_mean")]
    log("\n== b - c per language (pp) [Holm within reference, 15 cells]")
    log(x[["judge", "reference", "language", "diff_pp", "lo", "hi", "bootstrap_p", "holm_p_within_reference"]].round(3).to_string(index=False))
    return full, curves, levels, con, refs


def kind_of(ref):
    return "cue_rule" if ref in C.CUES else ("layout_forest" if ref == FOREST else "source_feature_baseline")


# ============================================================ part 2: E1 judge behaviour vs the mean-line cue
ARMS = {"text": "text", "image_rerun": "image_rerun", "image_archive": "image_archive"}


def e1_frame(cues):
    P = pd.read_csv(C.E1 / "results_dornfix/paired.csv", low_memory=False)
    assert (P.scope == "full").all() and len(P) == 5 * 8809
    lab = pd.read_csv(C.LABEL_DIR / "rq1_pairs_9000_seed42.csv").set_index("protocol_pair_id")
    vi = cues.loc[P.snippet_i, "mean_nonempty_line_length"].to_numpy()
    vj = cues.loc[P.snippet_j, "mean_nonempty_line_length"].to_numpy()
    P["cue_short"] = np.where(vi < vj, P.snippet_i, np.where(vi > vj, P.snippet_j, None))
    P["cue_defined"] = P.cue_short.notna()
    P["cue_right"] = P.cue_defined & (P.cue_short == P.human_preference)
    P["dlen"] = vi - vj
    P["dz"] = (lab.loc[P.protocol_pair_id, "human_score_i_z"].astype(float).to_numpy()
               - lab.loc[P.protocol_pair_id, "human_score_j_z"].astype(float).to_numpy())
    assert (lab.loc[P.protocol_pair_id, "human_preference"].to_numpy() == P.human_preference.to_numpy()).all()
    # orientation check: preferred snippet has the higher z
    pref_i = (P.human_preference == P.snippet_i).to_numpy()
    assert ((P.dz.to_numpy() > 0) == pref_i).all()
    for col in [c for c in P.columns if c.endswith(("_accepted",))]:
        P[col] = P[col].astype(bool)
    return P


def eqw(values_by_lang: dict, W: dict):
    """values_by_lang: lang -> array (NaN = not in sample). Returns per-language (pt, bt, n) and eqw (pt, bt)."""
    res = {}
    for l in C.LANGS:
        v = values_by_lang[l]
        pt, bt = C.wmean(v, W[l])
        res[l] = (pt, bt, int((~np.isnan(v)).sum()))
    res["equal_weight_mean"] = (float(np.mean([res[l][0] for l in C.LANGS])), np.mean([res[l][1] for l in C.LANGS], 0),
                                sum(res[l][2] for l in C.LANGS))
    return res


def part2(P):
    design = P[P.model_key == "qwen"][["protocol_pair_id", "language", "cluster_i", "cluster_j"]].reset_index(drop=True)
    for m in C.JUDGES:
        assert (P[P.model_key == m].protocol_pair_id.to_numpy() == design.protocol_pair_id.to_numpy()).all()
    t0 = time.time()
    W = C.weights_e1(design)
    log(f"\nE1 bootstrap weights built in {time.time() - t0:.0f}s")
    # reproduction of E1's own interval for one cell (average accuracy, text, Qwen2.5, equal-weight mean)
    met = pd.read_csv(C.E1 / "results_dornfix/metrics_by_model_language.csv")
    q = P[P.model_key == "qwen"]
    r = eqw({l: q.text_avg_correct.astype(float).to_numpy()[(q.language == l).to_numpy()] for l in C.LANGS}, W)
    ref = met[(met.scope == "full") & (met.model_key == "qwen") & (met.input == "text") & (met.language == "equal_weight_mean")].iloc[0]
    lo, hi = C.ci(100 * r["equal_weight_mean"][1])
    log(f"E1 bootstrap reproduction (Qwen2.5 text average accuracy): {100 * r['equal_weight_mean'][0]:.4f} [{lo:.4f}, {hi:.4f}] vs "
        f"E1 {ref.average_accuracy_pct:.4f} [{ref.average_accuracy_ci_lo:.4f}, {ref.average_accuracy_ci_hi:.4f}]")
    assert C.SMOKE or (abs(lo - ref.average_accuracy_ci_lo) < 1e-3 and abs(hi - ref.average_accuracy_ci_hi) < 1e-3)

    rows_pick, rows_split, rows_follow = [], [], []
    store = {}
    for m, name in C.JUDGES.items():
        d = P[P.model_key == m].reset_index(drop=True)
        lm = {l: (d.language == l).to_numpy() for l in C.LANGS}
        defined = d.cue_defined.to_numpy(); right = d.cue_right.to_numpy()
        for arm in ARMS:
            ch = d[f"{arm}_avg_choice"]; st = d[f"{arm}_strict_choice"]; acc = d[f"{arm}_accepted"].to_numpy()
            avg_c = d[f"{arm}_avg_correct"].astype(float).to_numpy()
            pick_short = np.where(defined, (ch == d.cue_short).to_numpy().astype(float), np.nan)
            avg_tie = d[f"{arm}_content_margin_c"].isna().to_numpy() | (d[f"{arm}_content_margin_c"] == 0).to_numpy()
            res = eqw({l: pick_short[lm[l]] for l in C.LANGS}, W)
            store[(m, arm, "pick_short")] = res
            for l, (pt, bt, n) in res.items():
                lo, hi = C.ci(100 * bt)
                rows_pick.append(dict(judge=name, input=arm, language=l, n_pairs=n, shorter_line_pick_pct=100 * pt, lo=lo, hi=hi,
                                      averaged_choice_ties_or_missing=int(avg_tie[lm[l]].sum()) if l in C.LANGS else int(avg_tie.sum())))
            # accuracy split by cue right / wrong
            for metric, vals in (("average_accuracy", avg_c),
                                 ("acceptance", acc.astype(float)),
                                 ("conditional_accuracy", np.where(acc, d[f"{arm}_accepted_correct"].astype(float).to_numpy(), np.nan))):
                parts = {}
                for cond, mask in (("cue_right", defined & right), ("cue_wrong", defined & ~right)):
                    v = np.where(mask, vals, np.nan)
                    parts[cond] = eqw({l: v[lm[l]] for l in C.LANGS}, W)
                    store[(m, arm, metric, cond)] = parts[cond]
                for l in C.LANGS + ["equal_weight_mean"]:
                    rr, ww = parts["cue_right"][l], parts["cue_wrong"][l]
                    dl = rr[1] - ww[1]
                    row = dict(judge=name, input=arm, metric=metric, language=l,
                               cue_right_pct=100 * rr[0], cue_right_lo=C.ci(100 * rr[1])[0], cue_right_hi=C.ci(100 * rr[1])[1], n_cue_right=rr[2],
                               cue_wrong_pct=100 * ww[0], cue_wrong_lo=C.ci(100 * ww[1])[0], cue_wrong_hi=C.ci(100 * ww[1])[1], n_cue_wrong=ww[2],
                               right_minus_wrong_pp=100 * (rr[0] - ww[0]), diff_lo=C.ci(100 * dl)[0], diff_hi=C.ci(100 * dl)[1])
                    rows_split.append(row)
            # accepted choices that follow the cue, when the cue conflicts with the ratings (and when it agrees)
            follow = np.where(acc & defined, (st == d.cue_short).to_numpy().astype(float), np.nan)
            for cond, mask in (("cue_conflicts_with_ratings", defined & ~right), ("cue_agrees_with_ratings", defined & right)):
                v = np.where(mask, follow, np.nan)
                res = eqw({l: v[lm[l]] for l in C.LANGS}, W)
                store[(m, arm, "follow", cond)] = res
                for l, (pt, bt, n) in res.items():
                    lo, hi = C.ci(100 * bt)
                    nden = int((mask & ~np.isnan(follow))[lm[l]].sum()) if l in C.LANGS else int((mask & ~np.isnan(follow)).sum())
                    nfol = int(np.nansum(v[lm[l]])) if l in C.LANGS else int(np.nansum(v))
                    rows_follow.append(dict(judge=name, input=arm, condition=cond, language=l, accepted_pairs=nden,
                                            accepted_following_cue=nfol, follow_cue_pct=100 * pt, lo=lo, hi=hi))
    pick = pd.DataFrame(rows_pick)
    # image minus text for the shorter-line pick rate
    diff_rows = []
    for m, name in C.JUDGES.items():
        for arm in ("image_rerun", "image_archive"):
            a, t = store[(m, arm, "pick_short")], store[(m, "text", "pick_short")]
            for l in C.LANGS + ["equal_weight_mean"]:
                dl = a[l][1] - t[l][1]; lo, hi = C.ci(100 * dl)
                diff_rows.append(dict(judge=name, image_arm=arm, language=l, image_minus_text_pp=100 * (a[l][0] - t[l][0]), lo=lo, hi=hi))
    pick.to_csv(OUT / "shorter_line_pick.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT / "shorter_line_pick_image_minus_text.csv", index=False)
    split = pd.DataFrame(rows_split); split.to_csv(OUT / "judge_accuracy_by_cue.csv", index=False)
    follow = pd.DataFrame(rows_follow); follow.to_csv(OUT / "accepted_follow_cue.csv", index=False)
    log("\n== averaged choice picks the shorter-mean-line snippet (%), equal-weight mean [95% CI]")
    x = pick[pick.language == "equal_weight_mean"]
    log(x.pivot_table(index="judge", columns="input", values="shorter_line_pick_pct").round(1).to_string())
    log("\n== image minus text, shorter-line pick (pp), equal-weight mean")
    x = pd.DataFrame(diff_rows); x = x[x.language == "equal_weight_mean"]
    log(x.round(2).to_string(index=False))
    log("\n== average accuracy split by whether the mean-line cue is right (%), equal-weight mean")
    x = split[(split.language == "equal_weight_mean") & (split.metric == "average_accuracy")]
    log(x[["judge", "input", "cue_right_pct", "n_cue_right", "cue_wrong_pct", "n_cue_wrong", "right_minus_wrong_pp", "diff_lo", "diff_hi"]].round(2).to_string(index=False))
    log("\n== accepted choices following the cue when it conflicts with the ratings (%), equal-weight mean")
    x = follow[(follow.language == "equal_weight_mean")]
    log(x.pivot_table(index="judge", columns=["condition", "input"], values="follow_cue_pct").round(1).to_string())
    return W, store


# ---------------------------------------------------------------- logistic model
def fit_logit(X, y, Wt, iters=50):
    """Weighted logistic regression for a batch of weight vectors Wt (R, n) by Newton steps. -> (R, k)."""
    R, k = Wt.shape[0], X.shape[1]
    beta = np.zeros((R, k))
    for _ in range(iters):
        eta = beta @ X.T
        p = 1 / (1 + np.exp(-eta))
        g = (Wt * (y - p)) @ X
        H = np.einsum("rn,ni,nj->rij", Wt * p * (1 - p), X, X)
        step = np.linalg.solve(H, g[..., None])[..., 0]
        beta += step
        if np.nanmax(np.abs(step)) < 1e-10:
            break
    return beta


def part3_logistic(P, W):
    rows = []
    for m, name in C.JUDGES.items():
        d = P[P.model_key == m].reset_index(drop=True)
        for arm in ARMS:
            c = d[f"{arm}_content_margin_c"].to_numpy(float)
            per = {}
            for l in C.LANGS:
                lm = (d.language == l).to_numpy()
                ok = lm & np.isfinite(c) & (c != 0)
                dl, dz = d.dlen.to_numpy()[ok], d.dz.to_numpy()[ok]
                X = np.column_stack([np.ones(ok.sum()), (dl - dl.mean()) / dl.std(), (dz - dz.mean()) / dz.std()])
                y = (c[ok] > 0).astype(float)
                pt = fit_logit(X, y, np.ones((1, ok.sum())))[0]
                Wl = W[l][:, ok[lm]]
                bt = np.concatenate([fit_logit(X, y, Wl[s:s + 500]) for s in range(0, Wl.shape[0], 500)])
                per[l] = (pt, bt, int(ok.sum()), int(lm.sum() - ok.sum()), float(dl.std()), float(dz.std()))
            per["equal_weight_mean"] = (np.mean([per[l][0] for l in C.LANGS], 0), np.mean([per[l][1] for l in C.LANGS], 0),
                                        sum(per[l][2] for l in C.LANGS), sum(per[l][3] for l in C.LANGS), np.nan, np.nan)
            for l, (pt, bt, n, nex, sdl, sdz) in per.items():
                row = dict(judge=name, input=arm, language=l, n_pairs=n, excluded_tie_or_missing=nex,
                           sd_line_length_diff_chars=sdl, sd_human_z_diff=sdz)
                for k, nm in enumerate(["intercept", "beta_line_length_diff_per_sd", "beta_human_z_diff_per_sd"]):
                    lo, hi = C.ci(bt[:, k])
                    row[nm] = pt[k]; row[nm + "_lo"] = lo; row[nm + "_hi"] = hi
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "logistic_choice_on_line_length_and_z.csv", index=False)
    log("\n== logistic model of the averaged choice (snippet i chosen) on the standardised mean-line-length difference "
        "(i - j) and human z difference (i - j); per-language fits, equal-weight mean of coefficients")
    x = out[out.language == "equal_weight_mean"]
    log(x[["judge", "input", "n_pairs", "beta_line_length_diff_per_sd", "beta_line_length_diff_per_sd_lo",
           "beta_line_length_diff_per_sd_hi", "beta_human_z_diff_per_sd", "beta_human_z_diff_per_sd_lo",
           "beta_human_z_diff_per_sd_hi"]].round(3).to_string(index=False))
    return out


# ============================================================ part 4: RQ3a frame
def part4(full, levels, con):
    rows = []
    D = levels[levels.quantity == "D_all_pairs"]
    for l in C.LANGS + ["equal_weight_mean"]:
        for j in C.JUDGES.values():
            if l == "equal_weight_mean":
                v = D[D.judge == j].value_pct.mean()
            else:
                v = D[(D.judge == j) & (D.language == l)].value_pct.iloc[0]
            rows.append(dict(language=l, tier="zero_shot_judge_order_averaged_D", system=j, accuracy_pct=v))
        for ref in REFS + BASES:
            f = full[(full.reference == ref) & (full.language == l)].iloc[0]
            tier = ("one_cue_rule" if ref in C.CUES else "layout_forest_supervised_10_features" if ref == FOREST
                    else "full_feature_baseline_supervised")
            rows.append(dict(language=l, tier=tier, system=ref, accuracy_pct=f.accuracy_pct, lo=f.lo, hi=f.hi,
                             is_reference_best=(l in BEST and BEST[l] == ref)))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "rq3a_frame_all_pairs.csv", index=False)
    log("\n== RQ3a frame, all pairs (%): judges (E8 package image verdicts, D), one-cue rules, layout forest, full-feature baselines")
    log(frame.pivot_table(index=["tier", "system"], columns="language", values="accuracy_pct").round(1).to_string())


def main():
    t0 = time.time()
    cues = C.snippet_table()
    cues.to_csv(OUT / "snippet_cues.csv")
    log(f"snippet cues: {len(cues)} snippets; rules prefer the smaller value; lengths on display text (tab = 4 columns)")
    pairs, pl, b = load_e8_inputs()
    log(f"pairs {len(pairs)} {pairs.language.value_counts().to_dict()}")
    forest = layout_forest(pairs, C.snippet_clusters())
    forest.reset_index().to_csv(OUT / "layout_forest_pair_scores.csv", index=False)
    full, curves, levels, con, refs = part1(pairs, pl, b, cues, forest)
    # verified anchors (sanity only)
    f = full[full.reference == "mean_nonempty_line_length"].set_index("language").accuracy_pct
    cv = curves[(curves.system == "mean_nonempty_line_length") & (curves.confidence == "abs_log_ratio") &
                (curves.language == "equal_weight_mean")].set_index("coverage").accuracy_pct
    log(f"\nanchor check (protocol, sanity not target): mean-line rule full {f['pooled']:.2f} pooled / {f['equal_weight_mean']:.2f} eqw "
        f"(CUDA {f['cuda']:.2f}, Java {f['java']:.2f}, Python {f['python']:.2f}); 25/50/75%: "
        f"{cv[0.25]:.2f}/{cv[0.5]:.2f}/{cv[0.75]:.2f}  [protocol: 65.9 (69.7, 64.6, 63.3); 77.2/74.1/69.5]")
    P = e1_frame(cues)
    W, store = part2(P)
    part3_logistic(P, W)
    part4(full, levels, con)
    meta = dict(cue_rules=C.CUES, rule_direction="smaller value preferred (shorter / fewer)",
                confidence="|log(v_i / v_j)| for cue rules, |score_i - score_j| for forest and baselines",
                ties="exact cue ties are errors in E8-format tables (E8 baseline rule); 0.5-credit column at full coverage",
                bootstrap="E8: 10,000 replicates, seed 20261216, fresh rng per language; E1-based tables: E1 draws",
                runtime_s=round(time.time() - t0, 1))
    (OUT / "settings.json").write_text(json.dumps(meta, indent=1) + "\n")
    log.write(OUT / "validation.log", "E14_A04_OK")
    print("E14_A04_OK")


if __name__ == "__main__":
    main()
