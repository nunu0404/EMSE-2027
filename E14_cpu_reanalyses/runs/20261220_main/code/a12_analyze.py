#!/usr/bin/env python3
"""E14 A12 -- policy guidance from existing data. Exploratory / post hoc. CPU only, no model call.
Writes analysis/A12/ (marker E14_A12_OK in analysis/A12/validation.log).

1. Stability of accepted sets (five-judge grid, labels_dorn_corrected pair set, 2,938 pairs). Policies:
   strict      = accept a pair when both orders choose the same snippet (strict parser primary, lenient alongside);
   margin-top-k = accept the k pairs with the largest |c| (c = order-averaged verdict-token margin, c != 0), decision
                 sign(c); k per language, either matched to the baseline strict acceptance count of that language
                 ("matched") or 25 / 50 / 75 % of the pairs; ties at the cut broken by pair id.
   Jaccard of the accepted pair sets (and of the accepted decisions = pair + chosen snippet) between the baseline
   rendering and each of the 16 other renderings (headline: Gaussian sigma = 1, the near-null change).
   Screening: share of the strict-policy display reversals (pair accepted under both renderings, different snippet)
   that are not kept by the margin policy under both renderings; and reversals that remain under the margin policy.
   Intervals: E7 snippet-cluster bootstrap (stats.py, seed 20261216, 10,000 replicates, one weight matrix per
   language); ratios pooled over languages (sum over pairs), per-language counts alongside.
2. Out-of-sample RQ2a gain on the 800 Brown pairs (E12, five judges, both parsers): averaged two-direction score
   (decision sign(m), m = (margin_XY - margin_YX)/2) vs random completion of the order-consistency policy
   (accepted pair: its choice; any other pair: 0.5 expected credit). Primary: exact-zero m = 0.5 credit (A13 rule);
   sensitivity: ties as errors (the rule of the earlier +0.6 / +2.7). E12 computes no intervals (dependence on 20
   participants and 80 methods); as there: per participant (20 x 40 decisions) min / median / max and leave one
   method out (80 recomputations) min-max. Aggregates only; no pair-level data are written.
   The optional leave-one-out Bradley-Terry reference is not computed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a05_a12_lib as L  # noqa: E402

S = L.S
OUT = L.ANA / "A12"
OUT.mkdir(parents=True, exist_ok=True)
log = L.Log(OUT / "validation.log")
L.env_ok()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
KS = ["matched", "25", "50", "75"]


def topk(q: pd.DataFrame, k: int) -> np.ndarray:
    """bool mask (q order) of the k pairs with the largest |c| (c != 0); ties broken by pair id (q sorted by pair id)."""
    a = np.abs(q.c.to_numpy())
    order = np.lexsort((np.arange(len(q)), -a))
    keep = np.zeros(len(q), bool); keep[order[:k]] = True
    return keep & (a > 0)


J, SC = [], []
for key in L.MODELS:
    P = L.load_grid(key)
    for parser in ("strict", "lenient"):
        T = L.by_cond(L.states(P, parser))
        W = L.grid_weights(T[L.BASE])
        ids = np.concatenate([W[l][0] for l in L.LANGS])
        cuts = np.cumsum([0] + [len(W[l][0]) for l in L.LANGS]); wl = [W[l][1] for l in L.LANGS]
        T = {c: q.loc[ids] for c, q in T.items()}
        base = T[L.BASE]
        kn = {}
        for k in KS:
            kn[k] = [int(base.accepted.to_numpy()[cuts[i]:cuts[i + 1]].sum()) if k == "matched"
                     else int(round(int(k) / 100 * (cuts[i + 1] - cuts[i]))) for i in range(3)]

        def policy(q, pol):
            if pol == "strict":
                return q.accepted.to_numpy(), q.chosen.to_numpy()
            keep = np.concatenate([topk(q.iloc[cuts[i]:cuts[i + 1]], kn[pol][i]) for i in range(3)])
            ch = np.where(q.c.to_numpy() > 0, q.snippet_i.to_numpy(), q.snippet_j.to_numpy())
            return keep, np.where(keep, ch, None)

        def pooled(num, den):
            pt = num.sum() / den.sum() if den.sum() else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                bn = sum(wl[i] @ num[cuts[i]:cuts[i + 1]] for i in range(3)); bd = sum(wl[i] @ den[cuts[i]:cuts[i + 1]] for i in range(3))
            return pt, bn / bd

        pols = ["strict"] + KS
        PB = {p: policy(base, p) for p in pols}
        for c in L.CONTRASTS:
            q = T[c]
            for pol in pols:
                (ab, cb), (aq, cq) = PB[pol], policy(q, pol)
                inter = (ab & aq).astype(float); union = (ab | aq).astype(float)
                dinter = (ab & aq & (cb == cq)).astype(float); dunion = ab.astype(float) + aq.astype(float) - dinter
                pt, bt = pooled(inter, union); dpt, dbt = pooled(dinter, dunion)
                J.append(dict(model=L.NAMES[key], parser=parser, condition=c, policy=pol if pol == "strict" else f"margin_top_{pol}",
                              accepted_base=int(ab.sum()), accepted_cond=int(aq.sum()), both=int(inter.sum()), either=int(union.sum()),
                              jaccard_pairs=pt, lo=S.ci(bt)[0], hi=S.ci(bt)[1], same_decision_both=int(dinter.sum()),
                              jaccard_decisions=dpt, dlo=S.ci(dbt)[0], dhi=S.ci(dbt)[1],
                              **{f"jaccard_pairs_{l}": inter[cuts[i]:cuts[i + 1]].sum() / union[cuts[i]:cuts[i + 1]].sum() for i, l in enumerate(L.LANGS)}))
            # screening of strict reversals by the margin policies
            (ab, cb), (aq, cq) = PB["strict"], policy(q, "strict")
            rev = ab & aq & (cb != cq)
            for pol in KS:
                (mb, mcb), (mq, mcq) = PB[pol], policy(q, pol)
                kept = mb & mq
                scr = (rev & ~kept).astype(float)
                pt, bt = pooled(scr, rev.astype(float))
                mrev = kept & (mcb != mcq)
                pt2, bt2 = pooled(mrev.astype(float), kept.astype(float))
                pt3, bt3 = pooled(rev.astype(float), (ab & aq).astype(float))
                SC.append(dict(model=L.NAMES[key], parser=parser, condition=c, margin_policy=f"margin_top_{pol}",
                               strict_jointly_accepted=int((ab & aq).sum()), strict_reversals=int(rev.sum()),
                               strict_reversal_rate=pt3, strict_rate_lo=S.ci(bt3)[0], strict_rate_hi=S.ci(bt3)[1],
                               screened_out=int(scr.sum()), share_screened_out=pt, lo=S.ci(bt)[0], hi=S.ci(bt)[1],
                               margin_jointly_kept=int(kept.sum()), margin_reversals=int(mrev.sum()), margin_reversal_rate=pt2,
                               margin_rate_lo=S.ci(bt2)[0], margin_rate_hi=S.ci(bt2)[1],
                               strict_reversals_kept_by_margin_and_still_reversed=int((rev & kept & (mcb != mcq)).sum())))
J, SC = pd.DataFrame(J), pd.DataFrame(SC)
J.to_csv(OUT / "accepted_set_jaccard.csv", index=False)
SC.to_csv(OUT / "reversal_screening_by_margin.csv", index=False)
log("== 1a. Jaccard of accepted pair sets, baseline vs sigma=1 (pooled; [95% CI]) ==")
q = J[J.condition == "gaussian_sigma_1"]
q = q.assign(txt=q.apply(lambda r: f"{r.jaccard_pairs:.3f} [{r.lo:.3f}, {r.hi:.3f}] (dec {r.jaccard_decisions:.3f})", axis=1))
log(q.pivot_table(index=["parser", "policy"], columns="model", values="txt", aggfunc="first").to_string())
log("\n== Jaccard (pairs) at every contrast, strict parser ==")
log(J[J.parser == "strict"].pivot_table(index=["condition"], columns=["policy", "model"], values="jaccard_pairs").round(3).T.to_string())
log("\n== 1b. strict display reversals screened out by margin-top-k (strict parser; selected contrasts) ==")
sel = ["gaussian_sigma_1", "friendly_light__fs20__wrap80__lnon", "monokai_dark__fs24__wrap80__lnon", "monokai_dark__fs20__wrap60__lnon",
       "no_indent", "no_blank_lines", "gaussian_sigma_4"]
q = SC[(SC.parser == "strict") & SC.condition.isin(sel)]
q = q.assign(txt=q.apply(lambda r: f"{r.screened_out}/{r.strict_reversals} {100 * r.share_screened_out:.0f}% ; m-rev {r.margin_reversals}/{r.margin_jointly_kept}", axis=1))
log(q.pivot_table(index=["condition", "margin_policy"], columns="model", values="txt", aggfunc="first").to_string())
agg = SC[SC.parser == "strict"].groupby(["model", "margin_policy"])[["strict_reversals", "screened_out", "margin_reversals", "margin_jointly_kept", "strict_jointly_accepted"]].sum()
agg["share_screened_out"] = agg.screened_out / agg.strict_reversals
agg["strict_rev_rate"] = agg.strict_reversals / agg.strict_jointly_accepted
agg["margin_rev_rate"] = agg.margin_reversals / agg.margin_jointly_kept
agg.to_csv(OUT / "reversal_screening_sum_over_16_contrasts.csv")
log("\n-- summed over the 16 contrasts (strict parser) --")
log(agg.round(3).to_string())

# ---------------------------------------------------------------- 2. E12 RQ2a gain on the Brown pairs
E12 = L.EXP / "E12_brown_comparisons/runs"
po = pd.concat([pd.read_csv(E12 / "20261218_main/analysis/pair_outcomes.csv"),
                pd.read_csv(E12 / "20261219_three_models/analysis/pair_outcomes.csv")], ignore_index=True)
summ = pd.concat([pd.read_csv(E12 / "20261219_three_models/analysis/five_models_summary.csv")])
E12N = {"qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B", "gemma4": "Gemma4-12B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}


def gain_parts(d):
    acc = (d.category == "same_method").to_numpy()
    agree = d.agree.fillna(False).astype(bool).to_numpy()
    rc = np.where(acc, agree.astype(float), 0.5)
    tie = (d.score_status == "tie").to_numpy()
    sa = d.score_agree.fillna(False).astype(bool).to_numpy().astype(float)
    assert set(d.score_status) <= {"decided", "tie"}
    av_half = np.where(tie, 0.5, sa); av_err = np.where(tie, 0.0, sa)
    return rc, av_half, av_err


G = []
for (mk, parser), d in po.groupby(["model", "parser"]):
    d = d.sort_values("pair"); assert len(d) == 800
    rc, avh, ave = gain_parts(d)
    s = summ[(summ.model == mk) & (summ.parser == parser)].iloc[0]
    assert int((d.category == "same_method").sum()) == s.same_method and int(d.agree.fillna(False).sum()) == s.agreed_accept_n
    assert int((d.score_status == "tie").sum()) == s.score_ties and int(d.score_agree.fillna(False).sum()) == s.score_agree_n
    r = dict(model=E12N[mk], parser=parser, pairs=800, accepted=int((d.category == "same_method").sum()),
             accepted_agree=int(d.agree.fillna(False).sum()), score_ties=int((d.score_status == "tie").sum()),
             random_completion_pct=100 * rc.mean(), averaged_ties_half_pct=100 * avh.mean(), averaged_ties_error_pct=100 * ave.mean(),
             gain_ties_half_pp=100 * (avh.mean() - rc.mean()), gain_ties_error_pp=100 * (ave.mean() - rc.mean()))
    gp = d.assign(g_h=avh - rc, g_e=ave - rc).groupby("judge")[["g_h", "g_e"]].mean() * 100
    assert len(gp) == 20 and (d.groupby("judge").size() == 40).all()
    r.update(participant_gain_half_min=gp.g_h.min(), participant_gain_half_median=gp.g_h.median(), participant_gain_half_max=gp.g_h.max(),
             participants_gain_half_positive=int((gp.g_h > 0).sum()), participants_gain_half_negative=int((gp.g_h < 0).sum()),
             participant_gain_error_min=gp.g_e.min(), participant_gain_error_median=gp.g_e.median(), participant_gain_error_max=gp.g_e.max())
    methods = sorted(set(d.X) | set(d.Y)); assert len(methods) == 80
    lh, le = [], []
    for mth in methods:
        k = ((d.X != mth) & (d.Y != mth)).to_numpy()
        lh.append(100 * (avh[k].mean() - rc[k].mean())); le.append(100 * (ave[k].mean() - rc[k].mean()))
    r.update(lomo_gain_half_min=min(lh), lomo_gain_half_max=max(lh), lomo_gain_error_min=min(le), lomo_gain_error_max=max(le))
    G.append(r)
G = pd.DataFrame(G)
G.to_csv(OUT / "brown_rq2a_gain.csv", index=False)
log("\n== 2. RQ2a gain on the 800 Brown pairs (pp; averaged score minus random completion) ==")
log(G[["model", "parser", "accepted", "accepted_agree", "score_ties", "random_completion_pct", "averaged_ties_half_pct",
       "averaged_ties_error_pct", "gain_ties_half_pp", "gain_ties_error_pp", "participant_gain_half_min", "participant_gain_half_median",
       "participant_gain_half_max", "participants_gain_half_positive", "lomo_gain_half_min", "lomo_gain_half_max"]].round(2).to_string(index=False))
chk = G[(G.parser == "strict")].set_index("model").gain_ties_error_pp
log(f"anchors (ties as errors): Qwen2.5 {chk['Qwen2.5-VL-7B']:+.2f} (reported +0.6), InternVL3.5 {chk['InternVL3.5-8B']:+.2f} (reported +2.7)")
assert round(chk["Qwen2.5-VL-7B"], 1) == 0.6 and round(chk["InternVL3.5-8B"], 1) == 2.7
log("Not computed: the optional leave-one-out Bradley-Terry reference on the 800 votes.")
log.write("E14_A12_OK")
