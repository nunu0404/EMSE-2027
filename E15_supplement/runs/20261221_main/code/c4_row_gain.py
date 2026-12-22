"""C4 (protocol section 2): width reversals and added rows (extension of E14 A10).

Cells: Monokai 20 px, 80 columns (baseline) vs Monokai 20 px, 60 columns; five-judge grid (E7), 2,938 pairs, corrected
labels. Loader: E14 a05_a12_lib (read-only import). Writes only under analysis/C4_row_gain/.

 1. Verification of the E14 A10 direction counts (ref wrap_reversal_direction.csv, contrast_set = wrap_anchored).
 2. New: among pairs accepted at 80 columns, outcome at 60 columns (kept / reversed / deferred) by the signed number
    of rows the 80-column winner gains over the other snippet:
        gain = (continuation rows at 60 - at 80 of the winner) - (same for the other snippet).
    Bins: negative / 0 / 1-2 / 3+. Reversal rate = reversed / accepted in both cells; deferral at 60 columns is a
    separate outcome with denominator = accepted at 80 columns.
 3. Logistic models (reversal among pairs accepted in both cells; deferral among pairs accepted at 80 columns) with
    row gain, 80-column length difference, language, rating difference and |c| at 80 columns.
Intervals: 95% percentile, snippet-cluster bootstrap within language (pair weight = product of the two snippet
multiplicities), 10,000 draws, seed 20261221, the same weights for all bins of a judge. No p values (no contrast is
named in the protocol for C4). Row gain is a property of the two source texts (long lines); it is not randomised and
it comes with the image resizing that the narrower canvas causes, so nothing here separates the two causally.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT + "")
R = EXP / "E15_supplement/runs/20261221_main"
OUT = R / "analysis/C4_row_gain"
sys.path.insert(0, str(EXP / "E14_cpu_reanalyses/runs/20261220_main/code"))
import a05_a12_lib as L  # noqa: E402

S = L.S
SEED, B = 20261221, 10_000
REF_TABLE = EXP / "E14_cpu_reanalyses/runs/20261220_main/analysis/A10/wrap_reversal_direction.csv"
META = EXP / "original_archive/data/render_metadata/grid_render_metadata.csv"
C80, C60 = L.WRAP60_ANCHORED
assert C80 == "monokai_dark__fs20__wrap80__lnon" and C60 == "monokai_dark__fs20__wrap60__lnon"
GAIN_BINS = ["negative", "0", "1-2", "3+"]
EXTRA_BINS = ["all", "positive (1+)", "0: no row added to either", "0: equal rows added (>0)", "unequal (any sign)"]
LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def weights(base: pd.DataFrame):
    """language -> (pair ids sorted, (B, n) weights); protocol seed, a fresh generator per language (as E14)."""
    clus = S.snippet_clusters()
    W = {}
    for lang in L.LANGS:
        f = base[base.language == lang].sort_index()
        W[lang] = (f.index.to_numpy(), S.pair_weights(clus[f.snippet_i].to_numpy(), clus[f.snippet_j].to_numpy(),
                                                       np.random.default_rng(SEED), B))
    return W


def ci(x):
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def rate(num, den, w, lang_slices):
    """pair-pooled ratio and language-equal-weight mean of ratios, each with bootstrap replicates."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = num.sum() / den.sum() if den.sum() else np.nan
        bt = (w @ num) / (w @ den)
        lp, lb = [], []
        for sl in lang_slices:
            if den[sl].sum() > 0:
                lp.append(num[sl].sum() / den[sl].sum())
                lb.append((w[:, sl] @ num[sl]) / (w[:, sl] @ den[sl]))
        if len(lp) == len(lang_slices):
            ept, ebt = float(np.mean(lp)), np.mean(lb, axis=0)   # NaN in a draw where a language cell is empty
        else:
            ept, ebt = np.nan, np.full(w.shape[0], np.nan)
    return pt, bt, ept, ebt


def irls(X, y, w, iters=40):
    """weighted logistic regression for a batch of weight vectors. X (n,p), y (n,), w (r,n) -> beta (r,p), ok (r,)."""
    r, p = w.shape[0], X.shape[1]
    beta = np.zeros((r, p))
    ok = np.ones(r, bool)
    eye = 1e-9 * np.eye(p)
    for _ in range(iters):
        eta = np.clip(beta @ X.T, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        g = (w * (y[None, :] - mu)) @ X
        H = np.einsum("rn,ni,nj->rij", w * mu * (1 - mu), X, X, optimize=True) + eye
        try:
            step = np.linalg.solve(H, g[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(beta)
            for q in range(r):
                try:
                    step[q] = np.linalg.solve(H[q], g[q])
                except np.linalg.LinAlgError:
                    ok[q] = False
        step = np.where(np.isfinite(step), step, 0.0)
        beta = beta + step
        if np.abs(step).max() < 1e-9:
            break
    eta = np.clip(beta @ X.T, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    g = (w * (y[None, :] - mu)) @ X
    conv = (np.abs(g).max(1) < 1e-5) & (np.abs(beta).max(1) < 15) & np.isfinite(beta).all(1)
    return beta, ok & conv


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(META, usecols=["rq0_id", "condition", "continuation_rows", "visual_rows", "image_width",
                                   "image_height"])
    m = m[m.condition.isin([C80, C60])]
    cr = m.pivot(index="rq0_id", columns="condition", values="continuation_rows")
    vr = m.pivot(index="rq0_id", columns="condition", values="visual_rows")
    ih = m.pivot(index="rq0_id", columns="condition", values="image_height")
    lab = pd.read_csv(L.LABELS / "rq2_pairs_3000_seed42.csv").set_index("protocol_pair_id")
    ref = pd.read_csv(REF_TABLE)
    ref = ref[ref.contrast_set == "wrap_anchored"]

    vrows, brows, crows, lrows, drows = [], [], [], [], []
    for key in L.MODELS:
        P = L.load_grid(key, conds={C80, C60})
        for parser in ("strict", "lenient"):
            T = L.by_cond(L.states(P, parser))
            W = weights(T[C80])
            ids = np.concatenate([W[l][0] for l in L.LANGS])
            assert len(ids) == 2938 and len(set(ids)) == 2938
            cuts = np.cumsum([0] + [len(W[l][0]) for l in L.LANGS])
            slices = [slice(cuts[k], cuts[k + 1]) for k in range(3)]
            # block weights: (B, n) with the language blocks side by side (each language has its own draws)
            w = np.concatenate([W[l][1] for l in L.LANGS], axis=1)
            A, Q = T[C80].loc[ids], T[C60].loc[ids]
            lang = A.language.to_numpy()
            si, sj = A.snippet_i.to_numpy(), A.snippet_j.to_numpy()
            acc80, acc60 = A.accepted.to_numpy(), Q.accepted.to_numpy()
            ch80, ch60 = A.chosen.to_numpy(), Q.chosen.to_numpy()
            both = acc80 & acc60
            rev = both & (ch80 != ch60)
            ai = (cr.loc[si, C60].to_numpy() - cr.loc[si, C80].to_numpy()).astype(int)
            aj = (cr.loc[sj, C60].to_numpy() - cr.loc[sj, C80].to_numpy()).astype(int)
            assert (ai >= 0).all() and (aj >= 0).all()
            no80 = (cr.loc[si, C80].to_numpy() == 0) & (cr.loc[sj, C80].to_numpy() == 0)

            # ---------- 1. verification of the A10 counts
            fewer = np.where(ai < aj, si, np.where(aj < ai, sj, None))
            uneq = ai != aj
            for pop, pm in (("all_pairs", np.ones(len(ids), bool)), ("no_softwrap_at_80", no80)):
                mine = dict(reversed_with_unequal_added_rows=int((rev & pm & uneq).sum()),
                            reversed_toward_fewer_added=int((rev & pm & uneq & (ch60 == fewer)).sum()),
                            stable_with_unequal_added_rows=int((both & ~rev & pm & uneq).sum()),
                            stable_choice_is_fewer=int((both & ~rev & pm & uneq & (ch60 == fewer)).sum()))
                k = ref[(ref.model == L.NAMES[key]) & (ref.parser == parser) & (ref.population == pop)]
                assert len(k) == 1
                row = dict(model=L.NAMES[key], parser=parser, contrast_set="wrap_anchored", population=pop)
                allok = True
                for c, v in mine.items():
                    row[c + "_recomputed"] = v
                    row[c + "_ref"] = int(k[c].iloc[0])
                    allok &= v == int(k[c].iloc[0])
                row["all_four_counts_match"] = bool(allok)
                # shares with protocol-seed intervals (ref intervals used seed 20261216)
                n1 = (rev & pm & uneq & (ch60 == fewer)).astype(float); d1 = (rev & pm & uneq).astype(float)
                n2 = (both & ~rev & pm & uneq & (ch60 == fewer)).astype(float); d2 = (both & ~rev & pm & uneq).astype(float)
                p1, b1, _, _ = rate(n1, d1, w, slices)
                p2, b2, _, _ = rate(n2, d2, w, slices)
                row.update(share_toward_fewer_pct=100 * p1, share_lo_seed20261221=100 * ci(b1)[0],
                           share_hi_seed20261221=100 * ci(b1)[1], ref_share_pct=float(k.share_toward_fewer_pct.iloc[0]),
                           ref_lo=float(k.lo.iloc[0]), ref_hi=float(k.hi.iloc[0]),
                           stable_share_fewer_pct=100 * p2, stable_lo_seed20261221=100 * ci(b2)[0],
                           stable_hi_seed20261221=100 * ci(b2)[1],
                           ref_stable_share_pct=float(k.stable_share_fewer_pct.iloc[0]),
                           diff_pp=100 * (p1 - p2), diff_lo_seed20261221=100 * ci(b1 - b2)[0],
                           diff_hi_seed20261221=100 * ci(b1 - b2)[1], ref_diff_pp=float(k.diff_pp.iloc[0]))
                vrows.append(row)

            # ---------- 2. signed row gain of the 80-column winner
            win_i = ch80 == si
            gain = np.where(acc80, np.where(win_i, ai - aj, aj - ai), 0)
            defer60 = acc80 & ~acc60
            sa, sb = Q[parser + "_ab"], Q[parser + "_ba"]
            parse_fail60 = (sa.isna() | sb.isna()).to_numpy()
            masks = {"negative": gain < 0, "0": gain == 0, "1-2": (gain >= 1) & (gain <= 2), "3+": gain >= 3,
                     "all": np.ones(len(ids), bool), "positive (1+)": gain >= 1,
                     "0: no row added to either": (ai == 0) & (aj == 0),
                     "0: equal rows added (>0)": (ai == aj) & (ai > 0), "unequal (any sign)": gain != 0}
            store = {}
            for gb, gm in masks.items():
                gm = gm & acc80
                d_acc80 = gm.astype(float)
                d_both = (gm & both).astype(float)
                n_rev = (gm & rev).astype(float)
                n_def = (gm & defer60).astype(float)
                r1 = rate(n_rev, d_both, w, slices)     # reversal among accepted in both
                r2 = rate(n_def, d_acc80, w, slices)    # deferral at 60 among accepted at 80
                r3 = rate(n_rev, d_acc80, w, slices)    # reversal among accepted at 80 (deferred in denominator)
                store[gb] = (r1, r2, r3)
                for scope, sl in [("pooled_pairs", slice(None))] + list(zip(L.LANGS, slices)):
                    if scope == "pooled_pairs":
                        q1, q2, q3 = (r1[0], r1[1]), (r2[0], r2[1]), (r3[0], r3[1])
                    else:
                        x1 = rate(n_rev[sl], d_both[sl], w[:, sl], [slice(None)])
                        x2 = rate(n_def[sl], d_acc80[sl], w[:, sl], [slice(None)])
                        x3 = rate(n_rev[sl], d_acc80[sl], w[:, sl], [slice(None)])
                        q1, q2, q3 = (x1[0], x1[1]), (x2[0], x2[1]), (x3[0], x3[1])
                    brows.append(dict(
                        model=L.NAMES[key], parser=parser, scope=scope, gain_bin=gb, primary_bin=gb in GAIN_BINS,
                        n_accepted_80=int(d_acc80[sl].sum()), n_deferred_60=int(n_def[sl].sum()),
                        n_deferred_60_parse_failure=int((gm & defer60 & parse_fail60)[sl].sum()),
                        n_deferred_60_order_disagreement=int((gm & defer60 & ~parse_fail60)[sl].sum()),
                        n_accepted_both=int(d_both[sl].sum()), n_reversed=int(n_rev[sl].sum()),
                        n_kept=int((d_both - n_rev)[sl].sum()),
                        reversal_pct_of_accepted_both=100 * q1[0], reversal_lo=100 * ci(q1[1])[0],
                        reversal_hi=100 * ci(q1[1])[1],
                        deferral60_pct_of_accepted_80=100 * q2[0], deferral_lo=100 * ci(q2[1])[0],
                        deferral_hi=100 * ci(q2[1])[1],
                        reversal_pct_of_accepted_80=100 * q3[0], reversal80_lo=100 * ci(q3[1])[0],
                        reversal80_hi=100 * ci(q3[1])[1],
                        boot_draws_empty_denominator=int(np.isnan(q1[1]).sum())))
                brows.append(dict(
                    model=L.NAMES[key], parser=parser, scope="language_equal_weight", gain_bin=gb,
                    primary_bin=gb in GAIN_BINS, n_accepted_80=int(d_acc80.sum()), n_deferred_60=int(n_def.sum()),
                    n_deferred_60_parse_failure=int((gm & defer60 & parse_fail60).sum()),
                    n_deferred_60_order_disagreement=int((gm & defer60 & ~parse_fail60).sum()),
                    n_accepted_both=int(d_both.sum()), n_reversed=int(n_rev.sum()), n_kept=int((d_both - n_rev).sum()),
                    reversal_pct_of_accepted_both=100 * r1[2], reversal_lo=100 * ci(r1[3])[0],
                    reversal_hi=100 * ci(r1[3])[1],
                    deferral60_pct_of_accepted_80=100 * r2[2], deferral_lo=100 * ci(r2[3])[0],
                    deferral_hi=100 * ci(r2[3])[1],
                    reversal_pct_of_accepted_80=100 * r3[2], reversal80_lo=100 * ci(r3[3])[0],
                    reversal80_hi=100 * ci(r3[3])[1], boot_draws_empty_denominator=int(np.isnan(r1[3]).sum())))
            # differences between bins (descriptive; same weights in both arms)
            for a_, b_ in (("3+", "negative"), ("1-2", "negative"), ("0", "negative"), ("positive (1+)", "negative"),
                           ("3+", "0"), ("1-2", "0")):
                for oi, oname in ((0, "reversal_pct_of_accepted_both"), (1, "deferral60_pct_of_accepted_80")):
                    ra, rb = store[a_][oi], store[b_][oi]
                    crows.append(dict(model=L.NAMES[key], parser=parser, outcome=oname, bin_a=a_, bin_b=b_,
                                      pooled_pairs_diff_pp=100 * (ra[0] - rb[0]),
                                      pooled_lo=100 * ci(ra[1] - rb[1])[0], pooled_hi=100 * ci(ra[1] - rb[1])[1],
                                      language_equal_weight_diff_pp=100 * (ra[2] - rb[2]),
                                      lew_lo=100 * ci(ra[3] - rb[3])[0], lew_hi=100 * ci(ra[3] - rb[3])[1],
                                      lew_boot_draws_undefined=int(np.isnan(ra[3] - rb[3]).sum())))

            # ---------- 3. logistic models
            win = np.where(win_i, si, sj); oth = np.where(win_i, sj, si)
            len80 = (vr.loc[win, C80].to_numpy() - vr.loc[oth, C80].to_numpy()) / 10.0     # per 10 rendered rows
            zi, zj = lab.loc[ids, "human_score_i_z"].to_numpy(), lab.loc[ids, "human_score_j_z"].to_numpy()
            zdiff = np.where(win_i, zi - zj, zj - zi)                                      # winner minus other
            absc = np.abs(A.c.to_numpy())
            sd_c = absc[acc80].std()
            abscs = absc / sd_c if sd_c > 0 else absc
            py, cu = (lang == "python").astype(float), (lang == "cuda").astype(float)
            drows.append(dict(model=L.NAMES[key], parser=parser, n_accepted_80=int(acc80.sum()),
                              gain_mean=float(gain[acc80].mean()), gain_sd=float(gain[acc80].std()),
                              gain_min=int(gain[acc80].min()), gain_max=int(gain[acc80].max()),
                              len80_diff_rows_sd=float(10 * len80[acc80].std()),
                              corr_gain_len80diff=float(np.corrcoef(gain[acc80], len80[acc80])[0, 1]),
                              corr_gain_zdiff=float(np.corrcoef(gain[acc80], zdiff[acc80])[0, 1]),
                              abs_c_sd=float(sd_c), zdiff_sd=float(zdiff[acc80].std()),
                              pairs_c_zero_at_80=int((A.c.to_numpy()[acc80] == 0).sum()),
                              image_height_ratio_60_over_80_median=float(np.median(
                                  np.concatenate([ih.loc[si, C60].to_numpy() / ih.loc[si, C80].to_numpy(),
                                                  ih.loc[sj, C60].to_numpy() / ih.loc[sj, C80].to_numpy()])))))
            specs = {
                "linear_gain": (["intercept", "gain_per_row", "len80_diff_per_10_rows", "python", "cuda",
                                 "rating_diff_winner_minus_other_z", "abs_c80_per_sd"],
                                lambda: np.column_stack([np.ones(len(ids)), gain, len80, py, cu, zdiff, abscs])),
                "binned_gain": (["intercept", "gain_negative_vs_0", "gain_1-2_vs_0", "gain_3+_vs_0",
                                 "len80_diff_per_10_rows", "python", "cuda", "rating_diff_winner_minus_other_z",
                                 "abs_c80_per_sd"],
                                lambda: np.column_stack([np.ones(len(ids)), gain < 0, (gain >= 1) & (gain <= 2),
                                                         gain >= 3, len80, py, cu, zdiff, abscs]).astype(float)),
            }
            for oname, pop, yv in (("reversal_among_accepted_both", both, rev), ("deferral60_among_accepted_80", acc80, defer60)):
                for sname, (names, build) in specs.items():
                    X = build()[pop].astype(float)
                    y = yv[pop].astype(float)
                    wp = w[:, pop]
                    bpt, okpt = irls(X, y, np.ones((1, len(y))))
                    bb = np.full((B, X.shape[1]), np.nan)
                    for s0 in range(0, B, 250):
                        bq, okq = irls(X, y, wp[s0:s0 + 250])
                        bq[~okq] = np.nan
                        bb[s0:s0 + 250] = bq
                    nfail = int(np.isnan(bb).any(1).sum())
                    for j, nm in enumerate(names):
                        lo, hi = ci(bb[:, j])
                        lrows.append(dict(model=L.NAMES[key], parser=parser, outcome=oname, spec=sname, term=nm,
                                          n=int(len(y)), events=int(y.sum()), point_converged=bool(okpt[0]),
                                          log_odds=float(bpt[0, j]), lo=lo, hi=hi,
                                          odds_ratio=float(np.exp(bpt[0, j])), or_lo=float(np.exp(lo)),
                                          or_hi=float(np.exp(hi)), boot_draws_not_converged=nfail,
                                          events_per_parameter=float(y.sum() / X.shape[1])))
            log(f"{L.NAMES[key]} {parser}: done at {time.time() - t0:.0f}s")

    V = pd.DataFrame(vrows); Bt = pd.DataFrame(brows); Ct = pd.DataFrame(crows); Lt = pd.DataFrame(lrows)
    Dt = pd.DataFrame(drows)
    V.to_csv(OUT / "c4_verify_direction_counts.csv", index=False)
    Bt.to_csv(OUT / "c4_reversal_by_row_gain.csv", index=False)
    Ct.to_csv(OUT / "c4_bin_differences.csv", index=False)
    Lt.to_csv(OUT / "c4_logit.csv", index=False)
    Dt.to_csv(OUT / "c4_design_descriptives.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.max_rows", 500,
                           "display.float_format", "{:.2f}".format):
        log("\n== 1. verification (wrap_anchored) ==")
        log(V[["model", "parser", "population", "reversed_toward_fewer_added_recomputed",
               "reversed_with_unequal_added_rows_recomputed", "stable_choice_is_fewer_recomputed",
               "stable_with_unequal_added_rows_recomputed", "all_four_counts_match"]].to_string(index=False))
        log(f"C4_VERIFY rows={len(V)} all_match={bool(V.all_four_counts_match.all())}")
        log("\n== 2. outcome at 60 columns by signed row gain of the 80-column winner (strict, pooled pairs) ==")
        q = Bt[(Bt.parser == "strict") & (Bt.scope == "pooled_pairs")]
        log(q[["model", "gain_bin", "n_accepted_80", "n_deferred_60", "n_accepted_both", "n_reversed",
               "reversal_pct_of_accepted_both", "reversal_lo", "reversal_hi", "deferral60_pct_of_accepted_80",
               "deferral_lo", "deferral_hi"]].to_string(index=False))
        log("\n== language-equal-weight (strict, primary bins) ==")
        q = Bt[(Bt.parser == "strict") & (Bt.scope == "language_equal_weight") & Bt.primary_bin]
        log(q[["model", "gain_bin", "reversal_pct_of_accepted_both", "reversal_lo", "reversal_hi",
               "deferral60_pct_of_accepted_80", "deferral_lo", "deferral_hi",
               "boot_draws_empty_denominator"]].to_string(index=False))
        log("\n== bin differences (strict) ==")
        log(Ct[Ct.parser == "strict"].to_string(index=False))
        log("\n== 3. logistic models (strict) ==")
        log(Lt[(Lt.parser == "strict") & (Lt.term != "intercept")].to_string(index=False))
        log("\n== design descriptives ==")
        log(Dt.to_string(index=False))
    (OUT / "c4_log.txt").write_text("\n".join(LOG) + "\n")
    print(f"C4_DONE_OK verify_all_match={bool(V.all_four_counts_match.all())} seconds={time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
