#!/usr/bin/env python3
"""E14 A08 - reference reliability (noise ceiling) on the corrected labels (exploratory / post hoc).

Re-runs the split-half analysis of code/estimate_noise_ceiling.py (the split-half function of the original script, sha256 cd5fa37f... of the full script;
its run_split_half_analysis() is imported unchanged) in two configurations:

  identity   the original inputs (results/rq1_model_battery_3lang_20260723/data/rq1_pairs_9000.csv, Dorn-Java
             rating column = snippet_id - 102, snippet 101 unmapped); must reproduce
             original_archive/results/diagnostics/noise_ceiling/ceiling_by_language_bin.csv (output of the original run) to the 4 printed decimals.
  corrected  labels_dorn_corrected/rq1_pairs_9000_seed42.csv (8,809 pairs; corrected Java strata) and the corrected
             Dorn-Java rating column (archive file k -> matrix column k - 100 counting the rater-id column, i.e.
             index snippet_id - 101 after dropping it; the rule used for Python/CUDA and by labels_dorn_corrected),
             so snippet 101 (rq0_0099) is now mapped.
Same seed (42), 1,000 splits, same pool order (Python, CUDA, Buse, Scalabrino, Dorn-Java) on one generator.

Additions (rules chosen here, recorded in validation.log):
  * Java within-benchmark ceilings combined over pools, pair-weighted, split by split (pools use independent
    splits, so aligning split s across pools gives a valid distribution): Buse+Dorn, and Buse+Dorn+Scalabrino.
  * Weak-reference flags for every Java pair of RQ1 (8,809), RQ2 (2,938) and E2 (883): within-Buse, within-Dorn,
    within-Scalabrino by |dz| stratum (hard 0.2-0.5 = 'Scalabrino small gap'), cross-benchmark.
    Weaker references = Scalabrino small-gap + cross-benchmark (no shared rater panel -> no ceiling defined).
  * Pre-declared sensitivity: judge Java results (E1 same-runner arms, results_dornfix/paired.csv, full scope) on
    within-benchmark Buse/Dorn pairs vs all Java pairs vs the weaker subsets. E1 metrics: rejection, conditional
    accuracy K/V, order-averaged accuracy D (E1 rule: exact-zero c = error) and D with 0.5 tie credit.
    Bootstrap: E1's (seed 20261216, 10,000 replicates, whitespace-cluster product weights, Java drawn first in
    chunks of 500); subset estimates are ratio estimators on the Java replicate weights.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
OUT = RUN / "analysis/A08"
LAB = ROOT / "labels_dorn_corrected"

spec = importlib.util.spec_from_file_location("nc", RUN / "code/estimate_noise_ceiling.py")
NC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NC)  # module level only defines constants/functions; main() is not called

ORIG_CEILING = ROOT / "original_archive/results/diagnostics/noise_ceiling/ceiling_by_language_bin.csv"
E1_PAIRED = ROOT / "E1_text_vs_image/results_dornfix/paired.csv"
E1_METRICS = ROOT / "E1_text_vs_image/results_dornfix/metrics_by_model_language.csv"
BINS = ["easy", "medium", "hard", "pooled"]
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def split_half_with_arrays(matrix, idx_i, idx_j, difficulties, rng, n_splits=NC.N_SPLITS):
    """Same computation and RNG use as NC.run_split_half_analysis, also returning per-split arrays."""
    n_raters, _ = matrix.shape
    effective = n_raters - 1 if n_raters % 2 else n_raters
    half = effective // 2
    all_means = np.nanmean(matrix, axis=0)
    all_z = (all_means - np.mean(all_means)) / np.std(all_means, ddof=0)
    all_dir = np.sign(all_z[idx_i] - all_z[idx_j])
    agree = np.zeros((n_splits, len(idx_i)))
    split = np.zeros((n_splits, len(idx_i)))
    for s in range(n_splits):
        perm = rng.permutation(n_raters)
        m1 = np.nanmean(matrix[perm[:half]], axis=0)
        m2 = np.nanmean(matrix[perm[half:effective]], axis=0)
        z1 = (m1 - np.mean(m1)) / np.std(m1, ddof=0)
        z2 = (m2 - np.mean(m2)) / np.std(m2, ddof=0)
        d1 = np.sign(z1[idx_i] - z1[idx_j])
        d2 = np.sign(z2[idx_i] - z2[idx_j])
        a1 = np.where(d1 == all_dir, np.where(d1 != 0, 1.0, 0.5), 0.0)
        a2 = np.where(d2 == all_dir, np.where(d2 != 0, 1.0, 0.5), 0.0)
        agree[s] = 0.5 * (a1 + a2)
        split[s] = np.where(d1 == d2, np.where(d1 != 0, 1.0, 0.5), 0.0)
    return agree, split


def load_inputs(corrected: bool):
    pairs = pd.read_csv(LAB / "rq1_pairs_9000_seed42.csv" if corrected else NC.PAIRS_FILE)
    ext = pd.read_csv(NC.SNIPPETS_EXT_FILE)
    java = pd.read_csv(NC.SNIPPETS_JAVA_FILE)
    pools = {}
    for lang, f in (("python", NC.DORN_PYTHON_FILE), ("cuda", NC.DORN_CUDA_FILE)):
        raw = pd.read_csv(f, header=None).iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        mat = raw[raw.notna().sum(axis=1) > 0].to_numpy()
        sub = ext[ext.language == lang]
        mp = dict(zip(sub.rq0_id, sub.original_snippet_id.astype(int)))
        pp = pairs[pairs.language == lang]
        pools[(lang, "Dorn")] = (mat, pp, mp)
    jp = pairs[pairs.language == "java"]
    buse = pd.read_csv(NC.BUSE_JAVA_FILE, header=None).iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy()
    mp = {r.rq0_id: int(r.snippet_id) - 1 for r in java[java.dataset_name == "Buse"].itertuples()}
    pools[("java", "Buse")] = (buse, jp[(jp.dataset_name_i == "Buse") & (jp.dataset_name_j == "Buse")], mp)
    scal = pd.read_csv(NC.SCALABRINO_JAVA_FILE).iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy()
    mp = {r.rq0_id: int(r.snippet_id) - 1 for r in java[java.dataset_name == "Scalabrino"].itertuples()}
    pools[("java", "Scalabrino")] = (scal, jp[(jp.dataset_name_i == "Scalabrino") & (jp.dataset_name_j == "Scalabrino")], mp)
    dj = pd.read_csv(NC.DORN_JAVA_FILE, header=None).iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    dj = dj[dj.notna().sum(axis=1) > 0].to_numpy()
    dsn = java[java.dataset_name == "Dorn"]
    dp = jp[(jp.dataset_name_i == "Dorn") & (jp.dataset_name_j == "Dorn")]
    if corrected:
        mp = {r.rq0_id: int(r.snippet_id) - 101 for r in dsn.itertuples()}
    else:
        mp = {r.rq0_id: int(r.snippet_id) - 102 for r in dsn.itertuples() if int(r.snippet_id) >= 102}
        dp = dp[(dp.snippet_i != "rq0_0099") & (dp.snippet_j != "rq0_0099")]
    pools[("java", "Dorn")] = (dj, dp, mp)
    return pairs, pools


ORDER = [("python", "Dorn"), ("cuda", "Dorn"), ("java", "Buse"), ("java", "Scalabrino"), ("java", "Dorn")]


def run(corrected: bool, with_arrays: bool):
    pairs, pools = load_inputs(corrected)
    rng = np.random.default_rng(NC.SEED)
    res, arrays = {}, {}
    for key in ORDER:
        mat, pp, mp = pools[key]
        ii = pp.snippet_i.map(mp).to_numpy()
        jj = pp.snippet_j.map(mp).to_numpy()
        assert not (pd.isna(ii).any() or pd.isna(jj).any()), key
        ii, jj = ii.astype(int), jj.astype(int)
        diff = pp.difficulty.to_numpy()
        if with_arrays:
            agree, split = split_half_with_arrays(mat, ii, jj, diff, rng)
            arrays[key] = (agree, split, diff, pp)
            r = {}
            for b in BINS:
                m = diff == b if b != "pooled" else np.ones(len(diff), bool)
                ha, sh = agree[:, m].mean(1), split[:, m].mean(1)
                r[b] = {"n_pairs": int(m.sum()), "n_raters": mat.shape[0],
                        "half_vs_all_mean": ha.mean(), "half_vs_all_ci_low": np.percentile(ha, 2.5),
                        "half_vs_all_ci_high": np.percentile(ha, 97.5), "split_half_mean": sh.mean(),
                        "split_half_ci_low": np.percentile(sh, 2.5), "split_half_ci_high": np.percentile(sh, 97.5)}
            res[key] = r
        else:
            res[key] = NC.run_split_half_analysis(mat, ii, jj, diff, rng)
    return pairs, pools, res, arrays


def to_rows(res, tag):
    rows = []
    for (lang, pool), r in res.items():
        for b in BINS:
            x = r[b]
            rows.append({"run": tag, "language": lang, "benchmark_pool": pool, "difficulty": b,
                         "n_pairs": x["n_pairs"], "n_raters": x["n_raters"],
                         "half_vs_all_pct": 100 * x["half_vs_all_mean"],
                         "half_vs_all_lo": 100 * x["half_vs_all_ci_low"], "half_vs_all_hi": 100 * x["half_vs_all_ci_high"],
                         "split_half_pct": 100 * x["split_half_mean"],
                         "split_half_lo": 100 * x["split_half_ci_low"], "split_half_hi": 100 * x["split_half_ci_high"],
                         "median_abs_half_to_half_dz_diff": x.get("median_abs_half_to_half_dz_diff", np.nan),
                         "prop_pairs_in_noise_band": x.get("prop_pairs_in_noise_band", np.nan)})
    return rows


def stratum(adz):
    return np.where(adz >= 1.0, "easy", np.where(adz >= 0.5, "medium", np.where(adz >= 0.2, "hard", "below_0.2")))


def ref_type(di, dj, adz):
    if di != dj:
        return "cross_benchmark"
    if di == "Scalabrino":
        return "within_Scalabrino_small_gap" if adz < 0.5 else "within_Scalabrino_gap_ge_0.5"
    return f"within_{di}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("E14 A08 (exploratory/post hoc): noise ceiling on labels_dorn_corrected/")

    # ---- 0. rating-column mapping check against the published / corrected means
    snip = pd.read_csv(LAB / "snippets_552_with_human_ratings.csv")
    _, pools = load_inputs(True)
    _, pools_old = load_inputs(False)
    for key in [("java", "Buse"), ("java", "Scalabrino"), ("java", "Dorn"), ("python", "Dorn"), ("cuda", "Dorn")]:
        for tag, pl in (("corrected", pools), ("original", pools_old)):
            mat, pp, mp = pl[key]
            means = np.nanmean(mat, axis=0)
            ids = [k for k in mp if k in set(snip.rq0_id)]
            pub = snip.set_index("rq0_id").human_mean_score.loc[ids].to_numpy()
            got = means[[mp[k] for k in ids]]
            dev = np.abs(got - pub)
            log(f"mapping {tag:9s} {key[0]:6s}/{key[1]:10s}: {len(ids)} snippets mapped; column mean = corrected "
                f"table mean (|dev|<1e-5) for {(dev < 1e-5).sum()}/{len(ids)}; max |dev| {dev.max():.4f}")
    # ---- 1. identity
    _, _, res_id, _ = run(corrected=False, with_arrays=False)
    rows_id = to_rows(res_id, "identity_original_inputs")
    orig = pd.read_csv(ORIG_CEILING)
    worst = 0.0
    for r in rows_id:
        o = orig[(orig.language == r["language"]) & (orig.benchmark_pool == r["benchmark_pool"])
                 & (orig.difficulty == r["difficulty"])].iloc[0]
        for a, b in (("half_vs_all_pct", "half_vs_all_agreement_mean"), ("half_vs_all_lo", "half_vs_all_agreement_ci_low"),
                     ("half_vs_all_hi", "half_vs_all_agreement_ci_high"), ("split_half_pct", "split_half_agreement_mean")):
            worst = max(worst, abs(round(r[a] / 100, 4) - o[b]))
        assert r["n_pairs"] == o.n_pairs
    log(f"identity run vs original ceiling_by_language_bin.csv (4 dp): max |dev| = {worst:.2g}")
    assert worst < 1e-9

    # ---- 2. corrected run (arrays) + check against the imported function on the same inputs
    pairs, pools, res, arrays = run(corrected=True, with_arrays=True)
    _, _, res_chk, _ = run(corrected=True, with_arrays=False)
    dev = max(abs(res[k][b][m] - res_chk[k][b][m]) for k in res for b in BINS
              for m in ("half_vs_all_mean", "half_vs_all_ci_low", "half_vs_all_ci_high", "split_half_mean"))
    log(f"array version vs imported run_split_half_analysis on corrected inputs: max |dev| = {dev:.2g}")
    assert dev < 1e-12
    rows = to_rows(res_chk, "corrected")
    # combined Java within-benchmark pools
    for name, keys in (("Buse+Dorn", [("java", "Buse"), ("java", "Dorn")]),
                       ("Buse+Dorn+Scalabrino", [("java", "Buse"), ("java", "Dorn"), ("java", "Scalabrino")])):
        for b in BINS:
            num_a = sum(arrays[k][0][:, (arrays[k][2] == b) if b != "pooled" else slice(None)].sum(1) for k in keys)
            num_s = sum(arrays[k][1][:, (arrays[k][2] == b) if b != "pooled" else slice(None)].sum(1) for k in keys)
            n = sum(int(((arrays[k][2] == b) if b != "pooled" else np.ones(len(arrays[k][2]), bool)).sum()) for k in keys)
            ha, sh = 100 * num_a / n, 100 * num_s / n
            rows.append({"run": "corrected", "language": "java", "benchmark_pool": f"within {name} (pair-weighted)",
                         "difficulty": b, "n_pairs": n, "n_raters": np.nan, "half_vs_all_pct": ha.mean(),
                         "half_vs_all_lo": np.percentile(ha, 2.5), "half_vs_all_hi": np.percentile(ha, 97.5),
                         "split_half_pct": sh.mean(), "split_half_lo": np.percentile(sh, 2.5),
                         "split_half_hi": np.percentile(sh, 97.5)})
    jp = pairs[pairs.language == "java"]
    ncross = int((jp.dataset_name_i != jp.dataset_name_j).sum())
    rows.append({"run": "corrected", "language": "java", "benchmark_pool": "cross-benchmark (undefined)",
                 "difficulty": "pooled", "n_pairs": ncross})
    ceil = pd.DataFrame(rows_id + rows)
    ceil.to_csv(OUT / "ceiling_by_language_pool_bin.csv", index=False)

    # before/after table
    on = []
    for r in rows:
        if r["benchmark_pool"] not in ("Dorn", "Buse", "Scalabrino"):
            continue
        o = [x for x in rows_id if x["language"] == r["language"] and x["benchmark_pool"] == r["benchmark_pool"]
             and x["difficulty"] == r["difficulty"]][0]
        on.append({"language": r["language"], "benchmark_pool": r["benchmark_pool"], "difficulty": r["difficulty"],
                   "n_pairs_old": o["n_pairs"], "half_vs_all_old": o["half_vs_all_pct"],
                   "n_pairs_new": r["n_pairs"], "half_vs_all_new": r["half_vs_all_pct"],
                   "half_vs_all_new_lo": r["half_vs_all_lo"], "half_vs_all_new_hi": r["half_vs_all_hi"],
                   "change_pp": r["half_vs_all_pct"] - o["half_vs_all_pct"]})
    on = pd.DataFrame(on)
    on.to_csv(OUT / "ceiling_old_vs_new.csv", index=False)

    # ---- 3. weak-reference flags for every Java pair set
    flag_rows = []
    sets = {"RQ1_8809": pd.read_csv(LAB / "rq1_pairs_9000_seed42.csv"),
            "RQ2_2938": pd.read_csv(LAB / "rq2_pairs_3000_seed42.csv")}
    e2 = pd.read_csv(LAB / "E2_scoring_ONLY.csv").merge(
        sets["RQ1_8809"][["pair_id", "snippet_i", "snippet_j", "dataset_name_i", "dataset_name_j", "language",
                          "abs_z_diff"]], on="pair_id", how="left")
    assert e2.abs_z_diff.notna().all(), "E2 pairs not all found in RQ1 file"
    sets["E2_883"] = e2
    pair_flags = []
    for name, d in sets.items():
        j = d[d.language == "java"].copy()
        j["ref_type"] = [ref_type(a, b, z) for a, b, z in zip(j.dataset_name_i, j.dataset_name_j, j.abs_z_diff)]
        j["stratum_from_abs_dz"] = stratum(j.abs_z_diff.to_numpy())
        j["weaker_reference"] = j.ref_type.isin(["cross_benchmark", "within_Scalabrino_small_gap"])
        for (rt, st), g in j.groupby(["ref_type", "stratum_from_abs_dz"]):
            flag_rows.append({"pair_set": name, "ref_type": rt, "stratum": st, "n_pairs": len(g)})
        for rt, g in j.groupby("ref_type"):
            flag_rows.append({"pair_set": name, "ref_type": rt, "stratum": "all", "n_pairs": len(g),
                              "share_of_java_pct": 100 * len(g) / len(j)})
        flag_rows.append({"pair_set": name, "ref_type": "WEAKER (cross + Scalabrino small gap)", "stratum": "all",
                          "n_pairs": int(j.weaker_reference.sum()),
                          "share_of_java_pct": 100 * j.weaker_reference.mean()})
        flag_rows.append({"pair_set": name, "ref_type": "ALL JAVA", "stratum": "all", "n_pairs": len(j),
                          "share_of_java_pct": 100.0})
        idc = "protocol_pair_id" if "protocol_pair_id" in j else "pair_id"
        pair_flags.append(j[[idc, "ref_type", "stratum_from_abs_dz", "weaker_reference"]]
                          .rename(columns={idc: "pair_key"}).assign(pair_set=name))
    pd.DataFrame(flag_rows).to_csv(OUT / "java_reference_types.csv", index=False)
    pd.concat(pair_flags).to_csv(OUT / "java_pair_reference_flags.csv", index=False)

    # ---- 4. judge Java results by reference type (E1 same-runner arms)
    p = pd.read_csv(E1_PAIRED, low_memory=False)
    p = p[(p.scope == "full") & (p.language == "java")]
    lab = sets["RQ1_8809"].set_index("protocol_pair_id")
    p = p.join(lab[["dataset_name_i", "dataset_name_j", "abs_z_diff"]], on="protocol_pair_id")
    p["ref_type"] = [ref_type(a, b, z) for a, b, z in zip(p.dataset_name_i, p.dataset_name_j, p.abs_z_diff)]
    first = p[p.model_key == p.model_key.iloc[0]]
    clusters = np.unique(np.concatenate([first.cluster_i, first.cluster_j]))
    cidx = {c: k for k, c in enumerate(clusters)}
    G = len(clusters)
    rng = np.random.default_rng(20261216)          # E1 SEED; Java is the first language drawn
    counts = np.concatenate([rng.multinomial(G, np.full(G, 1.0 / G), size=500).astype(np.float64)
                             for _ in range(20)])  # 10,000 replicates in E1's chunks of 500
    subsets = {"all_java": lambda d: np.ones(len(d), bool),
               "within_Buse_or_Dorn": lambda d: d.ref_type.isin(["within_Buse", "within_Dorn"]).to_numpy(),
               "within_Buse": lambda d: (d.ref_type == "within_Buse").to_numpy(),
               "within_Dorn": lambda d: (d.ref_type == "within_Dorn").to_numpy(),
               "within_Scalabrino_all": lambda d: d.ref_type.str.startswith("within_Scalabrino").to_numpy(),
               "within_Scalabrino_small_gap": lambda d: (d.ref_type == "within_Scalabrino_small_gap").to_numpy(),
               "cross_benchmark": lambda d: (d.ref_type == "cross_benchmark").to_numpy(),
               "excluding_weaker": lambda d: ~d.ref_type.isin(["cross_benchmark", "within_Scalabrino_small_gap"]).to_numpy()}
    jrows = []
    e1m = pd.read_csv(E1_METRICS)
    max_e1_dev = 0.0
    for model, d in p.groupby("model_key", sort=False):
        d = d.reset_index(drop=True)
        gi = d.cluster_i.map(cidx).to_numpy()
        gj = d.cluster_j.map(cidx).to_numpy()
        W = counts[:, gi] * counts[:, gj]
        for arm, label in (("text", "text"), ("image_archive", "archive"), ("image_rerun", "image")):
            acc = d[f"{arm}_accepted"].astype(bool).to_numpy()
            kc = d[f"{arm}_accepted_correct"].astype(bool).to_numpy()
            dc = d[f"{arm}_avg_correct"].astype(bool).to_numpy()
            tie = d[f"{arm}_content_tie"].astype(bool).to_numpy()
            dh = dc + 0.5 * tie
            for sname, fn in subsets.items():
                m = fn(d)
                Wm = W[:, m]
                n = int(m.sum())
                rec = {"model": model, "input": label, "subset": sname, "n_pairs": n}
                for met, num, den in (("rejection_pct", ~acc, None), ("conditional_accuracy_pct", kc, acc),
                                      ("average_accuracy_pct", dc, None), ("average_accuracy_tie_half_pct", dh, None)):
                    num_m = num[m].astype(float)
                    den_m = np.ones(n) if den is None else den[m].astype(float)
                    pt = 100 * num_m.sum() / den_m.sum()
                    bt = 100 * (Wm @ num_m) / (Wm @ den_m)
                    rec[met] = pt
                    rec[met.replace("_pct", "_lo")], rec[met.replace("_pct", "_hi")] = np.nanpercentile(bt, [2.5, 97.5])
                    if sname == "all_java" and met in ("average_accuracy_pct", "rejection_pct", "conditional_accuracy_pct"):
                        e = e1m[(e1m.scope == "full") & (e1m.model_key == model) & (e1m.input == label)
                                & (e1m.language == "java")].iloc[0]
                        col = met.replace("_pct", "")
                        dv = max(abs(pt - e[f"{col}_pct"]), abs(rec[met.replace('_pct', '_lo')] - e[f"{col}_ci_lo"]),
                                 abs(rec[met.replace('_pct', '_hi')] - e[f"{col}_ci_hi"]))
                        max_e1_dev = max(max_e1_dev, dv)
                rec["content_ties"] = int(tie[m].sum())
                jrows.append(rec)
    jr = pd.DataFrame(jrows)
    jr.to_csv(OUT / "judge_java_by_reference_type.csv", index=False)
    log(f"reproduction of E1 Java (all pairs) rejection / K/V / D point + CI from paired.csv: max |dev| = {max_e1_dev:.2g} pp")
    assert max_e1_dev < 1e-3

    # ---- log headline
    log("\n== half-vs-all ceiling, old (original inputs) -> new (corrected), %")
    for r in on.itertuples():
        log(f"{r.language:6s} {r.benchmark_pool:10s} {r.difficulty:6s}: {r.half_vs_all_old:6.2f} (n {r.n_pairs_old}) -> "
            f"{r.half_vs_all_new:6.2f} [{r.half_vs_all_new_lo:6.2f}, {r.half_vs_all_new_hi:6.2f}] (n {r.n_pairs_new}) "
            f"change {r.change_pp:+.2f}")
    log("\n== combined Java within-benchmark ceilings (corrected)")
    for r in ceil[(ceil.run == "corrected") & ceil.benchmark_pool.str.startswith("within")].itertuples():
        log(f"{r.benchmark_pool:38s} {r.difficulty:6s}: {r.half_vs_all_pct:6.2f} [{r.half_vs_all_lo:6.2f}, "
            f"{r.half_vs_all_hi:6.2f}] n {r.n_pairs}")
    log(f"Java cross-benchmark pairs (RQ1 corrected): {ncross} (ceiling undefined)")
    log("\n== Java reference types (share of Java pairs)")
    fr = pd.DataFrame(flag_rows)
    for r in fr[fr.stratum == "all"].itertuples():
        log(f"{r.pair_set:9s} {r.ref_type:40s} {r.n_pairs:5d} {r.share_of_java_pct:5.1f}%")
    log("\n== judge Java averaged accuracy D (E1 rule) by reference type, %")
    piv = jr.pivot_table(index=["model", "input"], columns="subset", values="average_accuracy_pct")
    log(piv[list(subsets)].round(1).to_string())
    log("\n== judge Java conditional accuracy K/V by reference type, %")
    piv = jr.pivot_table(index=["model", "input"], columns="subset", values="conditional_accuracy_pct")
    log(piv[list(subsets)].round(1).to_string())
    log("\nA08_OK")
    (OUT / "validation.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
