#!/usr/bin/env python3
"""E8 parts A and B (see protocol.md).  CPU only; reads the public package, writes analysis/."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import stats as S
PKG = S.PKG
OUT = RUN / "analysis"; OUT.mkdir(exist_ok=True)
JUDGES = {"gemma4": "Gemma4-12B", "qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B",
          "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
BASES = ["multilayer_perceptron", "svr", "voting_lr_nb_rf"]
BEST = {"java": "multilayer_perceptron", "python": "voting_lr_nb_rf", "cuda": "svr"}
LANGS = ["java", "python", "cuda"]
GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)
log_lines = []


def log(m=""):
    print(m, flush=True); log_lines.append(str(m))


def incl(conf, k):
    """inclusion weights (0..1) of the k most confident items; ties at the cut share the remaining places."""
    n = len(conf)
    if k >= n:
        return np.ones(n)
    thr = np.sort(conf)[::-1][int(np.ceil(k)) - 1]
    w = (conf > thr).astype(float)
    tied = conf == thr
    w[tied] = (k - w.sum()) / tied.sum()
    return w


def main():
    pairs = pd.read_csv(PKG / "data/pairs/rq1_pairs_9000_seed42.csv").set_index("protocol_pair_id")
    pl = pd.concat([pd.read_csv(PKG / f"results/rq1_viability/pair_level/{f}") for f in
                    ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv")])
    pl = pl[pl.model_key.isin(JUDGES)].copy()
    # the two pair-level files name the content margin differently
    pl["content_margin"] = pl["content_margin"].where(pl["content_margin"].notna(), pl["content_margin_c"])
    miss = pl.content_margin.isna().groupby(pl.model_key).sum()
    log("pairs without a content margin (ranked last, counted as errors as in the package): " + str(miss.to_dict()))
    assert miss.sum() == 12 and pl.groupby("model_key").content_margin.nunique().min() > 20
    assert pl.groupby("model_key").size().eq(9000).all() and pl.model_key.nunique() == 5
    b = pd.read_csv(PKG / "data/features_and_baseline_predictions/java/ml_replication/canonical_pairwise_predictions.csv")
    b["language"] = b.language.str.lower()
    assert len(b) == 27000 and not b.duplicated(["model", "protocol_pair_id"]).any()
    clus = S.snippet_clusters()
    rows_curve, rows_m, rows_b, rows_split = [], [], [], []
    boot = {}          # (judge, lang, contrast, base) -> replicate vector
    for lang in LANGS:
        ids = pairs.index[pairs.language == lang]
        assert len(ids) == 3000
        ci_, cj_ = clus[pairs.loc[ids, "snippet_i"]].to_numpy(), clus[pairs.loc[ids, "snippet_j"]].to_numpy()
        W = S.pair_weights(ci_, cj_, np.random.default_rng(S.SEED))
        base = {}
        for m in BASES:
            d = b[(b.model == m) & (b.language == lang)].set_index("protocol_pair_id").loc[ids]
            base[m] = (d.is_correct.astype(float).to_numpy(), (d.predicted_score_i - d.predicted_score_j).abs().to_numpy())
        ratio = lambda num, den: (W @ num) / (W @ den)
        for m in BASES:
            cor, conf = base[m]
            for q in GRID:
                w = incl(conf, q * 3000)
                rows_curve.append(dict(system=m, kind="baseline", language=lang, coverage=q, accuracy_pct=100 * (w @ cor) / w.sum()))
        # part B: optimism of best-of-three
        accs = np.stack([W @ base[m][0] / W.sum(1) for m in BASES])
        obs = np.array([base[m][0].mean() for m in BASES])
        rows_b.append(dict(language=lang, row="best_of_three_optimism_pp", value=100 * (accs.max(0).mean() - obs.max()),
                           note="mean over bootstrap replicates of max accuracy minus observed max"))
        # part B: split selection
        rng = np.random.default_rng(S.SEED + 1)
        groups = np.unique(np.concatenate([ci_, cj_]))
        chosen, acc_ch, acc_best, heldD = [], [], [], {j: [] for j in JUDGES}
        D = {}
        for j in JUDGES:
            d = pl[pl.model_key == j].set_index("pair_id").loc[ids]
            D[j] = d
        for _ in range(2000):
            h1 = set(rng.permutation(groups)[: len(groups) // 2].tolist())
            in1 = np.array([a in h1 and c in h1 for a, c in zip(ci_, cj_)])
            in2 = np.array([a not in h1 and c not in h1 for a, c in zip(ci_, cj_)])
            pick = max(BASES, key=lambda m: base[m][0][in1].mean())
            chosen.append(pick); acc_ch.append(base[pick][0][in2].mean()); acc_best.append(base[BEST[lang]][0][in2].mean())
            for j in JUDGES:
                heldD[j].append(D[j].debiased_correct.astype(float).to_numpy()[in2].mean() - base[pick][0][in2].mean())
        ch = pd.Series(chosen).value_counts(normalize=True)
        rows_split.append(dict(language=lang, judge="", quantity="held_out_accuracy_of_chosen_baseline_pct", mean=100 * np.mean(acc_ch),
                               p2_5=100 * np.percentile(acc_ch, 2.5), p97_5=100 * np.percentile(acc_ch, 97.5),
                               chosen_share=json.dumps({k: round(float(v), 3) for k, v in ch.items()})))
        rows_split.append(dict(language=lang, judge="", quantity="held_out_accuracy_of_reference_best_pct", mean=100 * np.mean(acc_best),
                               p2_5=100 * np.percentile(acc_best, 2.5), p97_5=100 * np.percentile(acc_best, 97.5), chosen_share=""))
        for j in JUDGES:
            x = np.array(heldD[j])
            rows_split.append(dict(language=lang, judge=JUDGES[j], quantity="D_minus_chosen_baseline_held_out_pp", mean=100 * x.mean(),
                                   p2_5=100 * np.percentile(x, 2.5), p97_5=100 * np.percentile(x, 97.5), chosen_share=""))
        for j, name in JUDGES.items():
            d = D[j]
            valid = d.valid.astype(bool).to_numpy(); corr = d.correct.astype(bool).to_numpy()
            Dc = d.debiased_correct.astype(float).to_numpy(); conf = d.content_margin.abs().fillna(-1).to_numpy()
            V = int(valid.sum()); E = (valid & corr).astype(float)
            for q in GRID:
                w = incl(conf, q * 3000)
                rows_curve.append(dict(system=name, kind="vlm_order_averaged_by_abs_c", language=lang, coverage=q,
                                       accuracy_pct=100 * (w @ Dc) / w.sum()))
            wv = valid.astype(float); wc = incl(conf, V)
            a_pt, a_bt = E.sum() / V, ratio(E, wv)
            b_pt, b_bt = (wc @ Dc) / V, ratio(wc * Dc, wc)
            rep = ratio(Dc, np.ones(3000))
            rows_m.append(dict(judge=name, language=lang, baseline="", n=3000, strict_valid=V, coverage_pct=100 * V / 3000,
                               quantity="a_strict_accuracy_on_accepted", value_pct=100 * a_pt, lo=100 * S.ci(a_bt)[0], hi=100 * S.ci(a_bt)[1]))
            rows_m.append(dict(judge=name, language=lang, baseline="", n=3000, strict_valid=V, coverage_pct=100 * V / 3000,
                               quantity="b_order_averaged_top_by_abs_c", value_pct=100 * b_pt, lo=100 * S.ci(b_bt)[0], hi=100 * S.ci(b_bt)[1]))
            rows_m.append(dict(judge=name, language=lang, baseline="", n=3000, strict_valid=V, coverage_pct=100.0,
                               quantity="D_all_pairs", value_pct=100 * Dc.mean(), lo=100 * S.ci(rep)[0], hi=100 * S.ci(rep)[1]))
            boot[(name, lang, "a_minus_b", "")] = (a_pt - b_pt, a_bt - b_bt)
            for m in BASES:
                cor, bconf = base[m]
                wb = incl(bconf, V)
                c_pt, c_bt = (wb @ cor) / V, ratio(wb * cor, wb)
                d_pt, d_bt = (wv @ cor) / V, ratio(wv * cor, wv)
                e_bt = ratio(cor, np.ones(3000))
                for qn, pt, bt in (("c_baseline_top_by_score_gap", c_pt, c_bt), ("d_baseline_on_judge_accepted", d_pt, d_bt),
                                   ("e_baseline_all_pairs", cor.mean(), e_bt)):
                    rows_m.append(dict(judge=name, language=lang, baseline=m, n=3000, strict_valid=V, coverage_pct=100 * V / 3000,
                                       quantity=qn, value_pct=100 * pt, lo=100 * S.ci(bt)[0], hi=100 * S.ci(bt)[1]))
                boot[(name, lang, "b_minus_c", m)] = (b_pt - c_pt, b_bt - c_bt)
                boot[(name, lang, "a_minus_c", m)] = (a_pt - c_pt, a_bt - c_bt)
                boot[(name, lang, "a_minus_d", m)] = (a_pt - d_pt, a_bt - d_bt)
                boot[(name, lang, "D_all_minus_baseline_all", m)] = (Dc.mean() - cor.mean(), rep - e_bt)
    # contrasts + equal-weight language mean
    rows_c = []
    keys = sorted({(j, c, m) for (j, l, c, m) in boot})
    for j, c, m in keys:
        parts = [boot[(j, l, c, m if (m != "reference_best") else BEST[l])] for l in LANGS]
        for l, (pt, bt) in zip(LANGS, parts):
            lo, hi = S.ci(bt)
            rows_c.append(dict(judge=j, contrast=c, baseline=m, language=l, diff_pp=100 * pt, lo=100 * lo, hi=100 * hi, bootstrap_p=S.boot_p(bt),
                               is_reference_best=(m == BEST[l])))
        pt = np.mean([p[0] for p in parts]); bt = np.mean([p[1] for p in parts], axis=0); lo, hi = S.ci(bt)
        rows_c.append(dict(judge=j, contrast=c, baseline=m, language="equal_weight_mean", diff_pp=100 * pt, lo=100 * lo, hi=100 * hi,
                           bootstrap_p=S.boot_p(bt), is_reference_best=False))
    for j in JUDGES.values():
        for c in ("b_minus_c", "a_minus_c", "a_minus_d", "D_all_minus_baseline_all"):
            parts = [boot[(j, l, c, BEST[l])] for l in LANGS]
            pt = np.mean([p[0] for p in parts]); bt = np.mean([p[1] for p in parts], axis=0); lo, hi = S.ci(bt)
            rows_c.append(dict(judge=j, contrast=c, baseline="reference_best_per_language", language="equal_weight_mean", diff_pp=100 * pt,
                               lo=100 * lo, hi=100 * hi, bootstrap_p=S.boot_p(bt), is_reference_best=True))
    C = pd.DataFrame(rows_c)
    prim = C[(C.contrast == "b_minus_c") & C.is_reference_best & (C.language != "equal_weight_mean")]
    assert len(prim) == 15
    h = S.holm({i: p for i, p in prim.bootstrap_p.items()})
    C["holm_p"] = pd.Series(h)
    C.to_csv(OUT / "matched_coverage_contrasts.csv", index=False)
    pd.DataFrame(rows_m).to_csv(OUT / "matched_coverage_levels.csv", index=False)
    pd.DataFrame(rows_curve).to_csv(OUT / "accuracy_coverage_curves.csv", index=False)
    pd.DataFrame(rows_b).to_csv(OUT / "baseline_optimism.csv", index=False)
    pd.DataFrame(rows_split).to_csv(OUT / "baseline_split_selection.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    log("== primary: order-averaged top-V by |c| minus reference-best baseline top-V by score gap (pp)")
    log(C.loc[prim.index, ["judge", "language", "diff_pp", "lo", "hi", "bootstrap_p", "holm_p"]].round(3).to_string(index=False))
    log("\n== equal-weight language means against the reference best")
    log(C[C.baseline == "reference_best_per_language"][["judge", "contrast", "diff_pp", "lo", "hi", "bootstrap_p"]].round(3).to_string(index=False))
    log("\n== strict rejection vs |c| selection at the same coverage (a - b)")
    log(C[C.contrast == "a_minus_b"][["judge", "language", "diff_pp", "lo", "hi"]].round(2).to_string(index=False))
    log("\n== D (all pairs) minus each baseline (all pairs)")
    log(C[(C.contrast == "D_all_minus_baseline_all") & (C.baseline != "reference_best_per_language")]
        .pivot_table(index=["judge", "language"], columns="baseline", values="diff_pp").round(2).to_string())
    log("\n== baseline selection"); log(pd.DataFrame(rows_b).round(3).to_string(index=False))
    log(pd.DataFrame(rows_split).round(2).to_string(index=False))
    (OUT / "validation.log").write_text("\n".join(log_lines) + "\nE8_ANALYSIS_OK\n"); print("E8_ANALYSIS_OK")


if __name__ == "__main__":
    main()
