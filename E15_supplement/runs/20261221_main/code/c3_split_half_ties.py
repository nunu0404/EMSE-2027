"""C3 (protocol section 2): rater split-half agreement, tie handling (extension of E14 A08).

Reads only: E14 A08 code (imported, not executed as a script), the rater matrices it reads, the corrected label file,
and the E14 output ceiling_by_language_pool_bin.csv. Writes only under analysis/C3_split_half/.

Steps
 1. Re-run a08.run(corrected=True) and compare with the `corrected` rows of the reference CSV (per-pool and combined rows).
 2. Re-draw the same 1,000 splits (seed 42, same generator stream and pool order) and decompose every pair x split:
      missing  : the half-vs-half direction is not a number (a half mean could not be computed)
      both_tied: both halves tied (existing rule scores 0.5)
      one_tied : exactly one half tied (existing rule scores 0)
      untied   : neither half tied; agree (1) or disagree (0)
    Rules compared: existing; agreement among pairs untied in both halves (ratio per split and pooled over splits);
    for reference also "any tie = 0.5".
 3. Scalabrino (9 raters, one left out, 4 vs 4): all 315 distinct splits enumerated (no Monte Carlo error).
 4. Snippet-cluster bootstrap (10,000, seed 20261221) of the split-averaged pair values: sampling of snippets, as
    opposed to the across-split percentiles, which describe the choice of raters only.
 5. Cross-study Java pairs: counted, no estimate (no same-panel assumption).
The quantity is agreement between two halves of a rater panel about the direction of a pair. It is not an accuracy
ceiling.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT + "")
R = EXP / "E15_supplement/runs/20261221_main"
OUT = R / "analysis/C3_split_half"
E14 = EXP / "E14_cpu_reanalyses/runs/20261220_main"
REF_TABLE = E14 / "analysis/A08/ceiling_by_language_pool_bin.csv"
SEED_BOOT, B = 20261221, 10_000
BINS = ["easy", "medium", "hard", "pooled"]

spec = importlib.util.spec_from_file_location("a08", E14 / "code/a08_noise_ceiling.py")
A08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A08)
NC = A08.NC
sys.path.insert(0, str(EXP / "E2_E6/common"))
import stats as S  # noqa: E402

LOG = []


def log(m=""):
    print(m, flush=True)
    LOG.append(str(m))


def halves(matrix, first, second):
    """direction of every snippet pair in the two halves, exactly as A08 (nanmean, z over all columns, sign)."""
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m1 = np.nanmean(matrix[first], axis=0)
            m2 = np.nanmean(matrix[second], axis=0)
        z1 = (m1 - np.mean(m1)) / np.std(m1, ddof=0)
        z2 = (m2 - np.mean(m2)) / np.std(m2, ddof=0)
    return m1, m2, z1, z2


def decompose(matrix, ii, jj, split_list):
    """per split x pair codes. returns dict of (n_splits, n_pairs) arrays + per-split missing-column counts."""
    n = len(split_list)
    P = len(ii)
    exist = np.zeros((n, P))
    miss = np.zeros((n, P), bool)
    both_t = np.zeros((n, P), bool)
    one_t = np.zeros((n, P), bool)
    unt = np.zeros((n, P), bool)
    agr = np.zeros((n, P), bool)
    nan_cols = np.zeros((n, 2), int)          # columns whose half mean is not computable (half 1, half 2)
    nan_pairs_direct = np.zeros(n, int)       # pairs with a snippet whose half mean is not computable
    for s, (first, second) in enumerate(split_list):
        m1, m2, z1, z2 = halves(matrix, first, second)
        nan_cols[s] = np.isnan(m1).sum(), np.isnan(m2).sum()
        nan_pairs_direct[s] = (np.isnan(m1[ii]) | np.isnan(m1[jj]) | np.isnan(m2[ii]) | np.isnan(m2[jj])).sum()
        with np.errstate(invalid="ignore"):
            d1 = np.sign(z1[ii] - z1[jj])
            d2 = np.sign(z2[ii] - z2[jj])
            exist[s] = np.where(d1 == d2, np.where(d1 != 0, 1.0, 0.5), 0.0)   # the A08 line, verbatim
        mi = np.isnan(d1) | np.isnan(d2)
        t1, t2 = (d1 == 0), (d2 == 0)
        miss[s] = mi
        both_t[s] = ~mi & t1 & t2
        one_t[s] = ~mi & (t1 ^ t2)
        unt[s] = ~mi & ~t1 & ~t2
        agr[s] = unt[s] & (d1 == d2)
    return dict(exist=exist, miss=miss, both_t=both_t, one_t=one_t, unt=unt, agr=agr, nan_cols=nan_cols,
                nan_pairs_direct=nan_pairs_direct)


def pct(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def summarise(D, mask, wts=None):
    """rows of numbers for one pair subset. across-split statistics; wts = split weights (enumeration: equal)."""
    n_s = D["exist"].shape[0]
    npair = int(mask.sum())
    ex = D["exist"][:, mask].mean(1)
    u = D["unt"][:, mask].sum(1).astype(float)
    a = D["agr"][:, mask].sum(1).astype(float)
    bt = D["both_t"][:, mask].sum(1).astype(float)
    ot = D["one_t"][:, mask].sum(1).astype(float)
    ms = D["miss"][:, mask].sum(1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(u > 0, a / u, np.nan)
    anyhalf = (a + 0.5 * (bt + ot)) / np.maximum(npair - ms, 1)
    ok = ~np.isnan(ratio)
    out = dict(n_pairs=npair, n_splits=n_s,
               existing_rule_pct=100 * ex.mean(), existing_lo=100 * pct(ex)[0], existing_hi=100 * pct(ex)[1],
               untied_both_agreement_pct_mean_of_splits=100 * np.nanmean(ratio) if ok.any() else np.nan,
               untied_lo=100 * pct(ratio[ok])[0] if ok.any() else np.nan,
               untied_hi=100 * pct(ratio[ok])[1] if ok.any() else np.nan,
               untied_both_agreement_pct_pooled_over_splits=100 * a.sum() / u.sum() if u.sum() else np.nan,
               any_tie_half_credit_pct=100 * anyhalf.mean(),
               share_both_tied_pct=100 * bt.sum() / (npair * n_s), share_one_tied_pct=100 * ot.sum() / (npair * n_s),
               share_untied_agree_pct=100 * a.sum() / (npair * n_s),
               share_untied_disagree_pct=100 * (u - a).sum() / (npair * n_s),
               share_missing_pct=100 * ms.sum() / (npair * n_s),
               pair_split_cells=npair * n_s, cells_both_tied=int(bt.sum()), cells_one_tied=int(ot.sum()),
               cells_untied=int(u.sum()), cells_untied_agree=int(a.sum()), cells_missing=int(ms.sum()),
               eff_denominator_untied_mean=u.mean(), eff_denominator_untied_min=int(u.min()),
               eff_denominator_untied_max=int(u.max()), splits_with_zero_untied=int((u == 0).sum()),
               pairs_ever_tied_in_a_half=int(((D["both_t"] | D["one_t"])[:, mask].any(0)).sum()),
               pairs_tied_in_a_half_in_every_split=int(((D["both_t"] | D["one_t"])[:, mask].all(0)).sum()))
    return out


def boot_rows(D, pp, mask, clus):
    """snippet-cluster bootstrap of split-averaged pair values (pair weight = product of snippet multiplicities)."""
    q = pp[mask]
    w = S.pair_weights(clus[q.snippet_i].to_numpy(), clus[q.snippet_j].to_numpy(), np.random.default_rng(SEED_BOOT), B)
    ex = D["exist"][:, mask].mean(0)
    a = D["agr"][:, mask].mean(0)
    u = D["unt"][:, mask].mean(0)
    den = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        be = (w @ ex) / den
        br = (w @ a) / (w @ u)
    return dict(existing_boot_lo=100 * np.nanpercentile(be, 2.5), existing_boot_hi=100 * np.nanpercentile(be, 97.5),
                untied_pooled_boot_lo=100 * np.nanpercentile(br, 2.5),
                untied_pooled_boot_hi=100 * np.nanpercentile(br, 97.5),
                boot_draws_without_untied=int(np.isnan(br).sum()),
                n_snippet_clusters=int(len(np.unique(np.concatenate([clus[q.snippet_i], clus[q.snippet_j]])))))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(REF_TABLE)
    ref = ref[ref.run == "corrected"].reset_index(drop=True)

    # ---------------- 1. reproduction with the E14 code itself
    pairs, pools, res, arrays = A08.run(corrected=True, with_arrays=True)
    rows = A08.to_rows(res, "corrected")
    for name, keys in (("Buse+Dorn", [("java", "Buse"), ("java", "Dorn")]),
                       ("Buse+Dorn+Scalabrino", [("java", "Buse"), ("java", "Dorn"), ("java", "Scalabrino")])):
        for b in BINS:
            sel = lambda k: (arrays[k][2] == b) if b != "pooled" else np.ones(len(arrays[k][2]), bool)  # noqa: E731
            num_a = sum(arrays[k][0][:, sel(k)].sum(1) for k in keys)
            num_s = sum(arrays[k][1][:, sel(k)].sum(1) for k in keys)
            n = sum(int(sel(k).sum()) for k in keys)
            ha, sh = 100 * num_a / n, 100 * num_s / n
            rows.append({"run": "corrected", "language": "java", "benchmark_pool": f"within {name} (pair-weighted)",
                         "difficulty": b, "n_pairs": n, "half_vs_all_pct": ha.mean(),
                         "half_vs_all_lo": np.percentile(ha, 2.5), "half_vs_all_hi": np.percentile(ha, 97.5),
                         "split_half_pct": sh.mean(), "split_half_lo": np.percentile(sh, 2.5),
                         "split_half_hi": np.percentile(sh, 97.5)})
    jp = pairs[pairs.language == "java"]
    ncross = int((jp.dataset_name_i != jp.dataset_name_j).sum())
    rows.append({"run": "corrected", "language": "java", "benchmark_pool": "cross-benchmark (undefined)",
                 "difficulty": "pooled", "n_pairs": ncross})
    mine = pd.DataFrame(rows)
    key = ["language", "benchmark_pool", "difficulty"]
    cmp_ = ref.merge(mine, on=key, how="outer", suffixes=("_ref", "_rerun"), indicator=True)
    assert (cmp_["_merge"] == "both").all(), cmp_["_merge"].value_counts()
    num_cols = ["n_pairs", "half_vs_all_pct", "half_vs_all_lo", "half_vs_all_hi", "split_half_pct", "split_half_lo",
                "split_half_hi"]
    devs = {}
    for c in num_cols:
        a_, b_ = cmp_[c + "_ref"].to_numpy(float), cmp_[c + "_rerun"].to_numpy(float)
        assert (np.isnan(a_) == np.isnan(b_)).all(), c
        devs[c] = float(np.nanmax(np.abs(a_ - b_)))
        cmp_["absdev_" + c] = np.abs(a_ - b_)
    cmp_.drop(columns="_merge").to_csv(OUT / "c3_reproduction_of_ref_corrected_rows.csv", index=False)
    log(f"reproduction: {len(cmp_)} corrected rows matched by key; max |deviation| per column: {devs}")
    repro_ok = max(devs.values()) < 1e-9
    log(f"C3_REPRODUCTION {'EXACT' if repro_ok else 'DIFFERS'} (tolerance 1e-9)")

    # ---------------- 2. same splits, decomposed
    clus = S.snippet_clusters()
    rng = np.random.default_rng(NC.SEED)
    out_rows, miss_rows, DD = [], [], {}
    for k in A08.ORDER:
        mat, pp, mp = pools[k]
        ii = pp.snippet_i.map(mp).to_numpy().astype(int)
        jj = pp.snippet_j.map(mp).to_numpy().astype(int)
        diff = pp.difficulty.to_numpy()
        n_raters = mat.shape[0]
        effective = n_raters - 1 if n_raters % 2 else n_raters
        half = effective // 2
        splits = []
        for _ in range(NC.N_SPLITS):
            perm = rng.permutation(n_raters)
            splits.append((perm[:half], perm[half:effective]))
        D = decompose(mat, ii, jj, splits)
        dev = float(np.abs(D["exist"] - arrays[k][1]).max())
        log(f"{k}: my split arrays vs A08 arrays max |dev| = {dev:.3g}")
        assert dev == 0.0, k
        DD[k] = (D, diff, pp)
        ratings_per_col = (~np.isnan(mat)).sum(0)
        miss_rows.append(dict(language=k[0], benchmark_pool=k[1], matrix_rows=n_raters, snippets=mat.shape[1],
                              rows_left_out_per_split=n_raters - effective, rows_per_half=half,
                              missing_cells=int(np.isnan(mat).sum()),
                              missing_cell_share_pct=100 * float(np.isnan(mat).mean()),
                              ratings_per_snippet_min=int(ratings_per_col.min()),
                              ratings_per_snippet_median=float(np.median(ratings_per_col)),
                              ratings_per_snippet_max=int(ratings_per_col.max()),
                              ratings_per_row_median=float(np.median((~np.isnan(mat)).sum(1))),
                              distinct_rating_values=int(len(np.unique(mat[~np.isnan(mat)]))),
                              splits=NC.N_SPLITS,
                              splits_with_an_uncomputable_half_mean=int((D["nan_cols"].sum(1) > 0).sum()),
                              max_uncomputable_snippets_in_a_half=int(D["nan_cols"].max()),
                              pair_split_cells_missing_direct=int(D["nan_pairs_direct"].sum()),
                              pair_split_cells_missing_after_z=int(D["miss"].sum())))
        for b in BINS:
            m = (diff == b) if b != "pooled" else np.ones(len(diff), bool)
            r = dict(language=k[0], benchmark_pool=k[1], difficulty=b, n_raters=n_raters, raters_per_half=half,
                     splits="1000 random (seed 42, A08 stream)")
            r.update(summarise(D, m))
            r.update(boot_rows(D, pp, m, clus))
            out_rows.append(r)
    # combined Java pools (split by split, pair-weighted, as A08)
    for name, keys in (("within Buse+Dorn (pair-weighted)", [("java", "Buse"), ("java", "Dorn")]),
                       ("within Buse+Dorn+Scalabrino (pair-weighted)",
                        [("java", "Buse"), ("java", "Dorn"), ("java", "Scalabrino")])):
        for b in BINS:
            parts = []
            for k in keys:
                D, diff, pp = DD[k]
                m = (diff == b) if b != "pooled" else np.ones(len(diff), bool)
                parts.append(({x: D[x][:, m] for x in ("exist", "miss", "both_t", "one_t", "unt", "agr")}, pp[m]))
            Dc = {x: np.concatenate([p[0][x] for p in parts], axis=1) for x in parts[0][0]}
            ppc = pd.concat([p[1] for p in parts])
            allm = np.ones(len(ppc), bool)
            r = dict(language="java", benchmark_pool=name, difficulty=b, n_raters=np.nan, raters_per_half=np.nan,
                     splits="1000 random (seed 42, A08 stream)")
            r.update(summarise(Dc, allm))
            r.update(boot_rows(Dc, ppc, allm, clus))
            out_rows.append(r)
    T = pd.DataFrame(out_rows)
    # Scalabrino first
    order = {("java", "Scalabrino"): 0}
    T["_o"] = [order.get((a, b), 1) for a, b in zip(T.language, T.benchmark_pool)]
    T = T.sort_values("_o", kind="stable").drop(columns="_o")
    T.to_csv(OUT / "c3_tie_rule_comparison.csv", index=False)
    pd.DataFrame(miss_rows).to_csv(OUT / "c3_missing_ratings_vs_ties.csv", index=False)

    # check: existing-rule column equals the reference value
    chk = T.merge(ref[key + ["split_half_pct", "n_pairs"]], on=key, how="left", suffixes=("", "_ref"))
    d2 = float(np.nanmax(np.abs(chk.existing_rule_pct - chk.split_half_pct)))
    log(f"decomposition table: existing-rule column vs ref split_half_pct, max |dev| = {d2:.3g} over {len(chk)} rows")
    assert d2 < 1e-9 and (chk.n_pairs == chk.n_pairs_ref).all()
    # identity: existing = agree + 0.5 * both_tied
    ident = float(np.abs(T.existing_rule_pct - (T.share_untied_agree_pct + 0.5 * T.share_both_tied_pct)).max())
    log(f"identity existing = untied-agree share + 0.5 x both-tied share: max |dev| = {ident:.3g}")
    assert ident < 1e-9

    # ---------------- 3. Scalabrino: all distinct 4-vs-4 splits with one rater left out
    mat, pp, mp = pools[("java", "Scalabrino")]
    assert mat.shape[0] == 9 and len(pp) == 430
    ii = pp.snippet_i.map(mp).to_numpy().astype(int)
    jj = pp.snippet_j.map(mp).to_numpy().astype(int)
    diff = pp.difficulty.to_numpy()
    splits = []
    for out_r in range(9):
        rest = [r for r in range(9) if r != out_r]
        for first in itertools.combinations(rest, 4):
            if rest[0] not in first:
                continue                      # unordered halves counted once
            second = [r for r in rest if r not in first]
            splits.append((np.array(first), np.array(second)))
    assert len(splits) == 315
    De = decompose(mat, ii, jj, splits)
    erows = []
    for b in BINS:
        m = (diff == b) if b != "pooled" else np.ones(len(diff), bool)
        r = dict(language="java", benchmark_pool="Scalabrino", difficulty=b, n_raters=9, raters_per_half=4,
                 splits="all 315 distinct (one rater out, 4 vs 4)")
        r.update(summarise(De, m))
        r.update(boot_rows(De, pp, m, clus))
        erows.append(r)
    Ex = pd.DataFrame(erows)
    Ex.to_csv(OUT / "c3_scalabrino_exhaustive_splits.csv", index=False)
    # per-pair table for Scalabrino (exhaustive)
    all_means = mat.mean(0)
    pr = pd.DataFrame(dict(protocol_pair_id=pp.protocol_pair_id.to_numpy(), snippet_i=pp.snippet_i.to_numpy(),
                           snippet_j=pp.snippet_j.to_numpy(), difficulty=diff, abs_z_diff=pp.abs_z_diff.to_numpy(),
                           all9_mean_i=all_means[ii], all9_mean_j=all_means[jj],
                           all9_mean_abs_diff=np.abs(all_means[ii] - all_means[jj]),
                           share_splits_both_tied=De["both_t"].mean(0), share_splits_one_tied=De["one_t"].mean(0),
                           share_splits_untied_agree=De["agr"].mean(0),
                           share_splits_untied_disagree=(De["unt"] & ~De["agr"]).mean(0),
                           existing_rule_score=De["exist"].mean(0)))
    pr.to_csv(OUT / "c3_scalabrino_per_pair_exhaustive.csv", index=False)
    # tie share by raw 9-rater mean gap (in rating points; means of 4 ratings move in steps of 0.25)
    g = np.round(pr.all9_mean_abs_diff * 9).astype(int)   # gap in ninths of a rating point
    gb = pd.cut(g, [-1, 0, 2, 4, 9, 18, 99], labels=["0", "1/9-2/9", "3/9-4/9", "5/9-1", ">1-2", ">2"])
    gt = pr.assign(gap_bin=gb).groupby("gap_bin", observed=False).agg(
        n_pairs=("existing_rule_score", "size"), share_both_tied=("share_splits_both_tied", "mean"),
        share_one_tied=("share_splits_one_tied", "mean"), share_untied_agree=("share_splits_untied_agree", "mean"),
        share_untied_disagree=("share_splits_untied_disagree", "mean"),
        existing_rule_score=("existing_rule_score", "mean")).reset_index()
    gt["untied_both_agreement_pooled"] = gt.share_untied_agree / (gt.share_untied_agree + gt.share_untied_disagree)
    gt.to_csv(OUT / "c3_scalabrino_by_rating_gap_exhaustive.csv", index=False)

    # cross-study
    pd.DataFrame([dict(language="java", benchmark_pool="cross-benchmark", n_pairs=ncross, estimate="not computed",
                       reason="the two snippets were rated by different panels in different studies; a split of one "
                              "common panel does not exist and no same-panel assumption is made")]).to_csv(
        OUT / "c3_cross_study_pairs.csv", index=False)

    # ---------------- log of the main numbers
    log("\n== headline (percent of pair x split cells unless stated) ==")
    show = ["benchmark_pool", "language", "difficulty", "n_pairs", "existing_rule_pct", "existing_lo", "existing_hi",
            "untied_both_agreement_pct_pooled_over_splits", "untied_pooled_boot_lo", "untied_pooled_boot_hi",
            "share_both_tied_pct", "share_one_tied_pct", "share_missing_pct", "eff_denominator_untied_mean"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        log(T[show].to_string(index=False))
        log("\nScalabrino, all 315 splits:")
        log(Ex[show + ["untied_both_agreement_pct_mean_of_splits", "untied_lo", "untied_hi", "existing_boot_lo",
                       "existing_boot_hi", "any_tie_half_credit_pct"]].to_string(index=False))
        log("\nScalabrino by 9-rater mean gap:")
        log(gt.to_string(index=False))
        log("\nmissing ratings:")
        log(pd.DataFrame(miss_rows).T.to_string())
    log(f"cross-study Java pairs: {ncross} (no estimate)")
    (OUT / "c3_log.txt").write_text("\n".join(LOG) + "\n")
    print("C3_DONE_OK repro_exact=%s" % repro_ok, flush=True)


if __name__ == "__main__":
    main()
