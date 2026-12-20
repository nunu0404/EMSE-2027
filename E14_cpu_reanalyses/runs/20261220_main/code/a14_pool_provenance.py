#!/usr/bin/env python3
"""E14 A14 - snippet-pool provenance (exploratory / post hoc). Writes no benchmark code text.

Sources (read only):
  benchmarks/downloads/{DatasetBW,DatasetDorn,Dataset}.zip                             the published archives
                                                                                       (benchmarks/fetch_benchmarks.sh)
  original_archive/data/snippets/snippets_552_with_human_ratings.csv                    the study pool (552 snippets)
  original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv  Java snippet_id = archive file number
  benchmarks/snippet_locator.csv                                               archive entry per kept snippet
  labels_dorn_corrected/snippets_552_with_human_ratings.csv                    corrected Dorn-Java means (check)

Kept vs dropped: an archive snippet is 'kept' when its normalised text (UTF-8, CRLF/CR -> LF, the rule of
benchmarks/rebuild_snippets.py) has the SHA-256 of a pool snippet's raw_code in the same benchmark and language;
cross-checked against the file number in pooled_313 / snippet_locator.

Per snippet (hash and numbers only): mean rating from the archive rating matrix (Buse oracle.csv columns 3..102;
Dorn java.csv column k-100 for file k; Scalabrino scores.csv 'Snippet<k>'), number and SD of ratings; length
features: lines, non-empty lines, characters, max line length, mean non-empty line length; exact and
whitespace-normalised duplicate groups across all archive Java snippets.
Inclusion-rule search (descriptive): duplicates, undecodable text, missing ratings, and every single-feature
threshold (best split accuracy); a rule is called 'reconstructed' only if it separates kept from dropped exactly.
Kept vs dropped comparison: n, mean, SD, median, IQR, range; Mann-Whitney U two-sided p (Holm within the
benchmark x feature family); standardised mean difference.
"""
from __future__ import annotations

import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
OUT = RUN / "analysis/A14"
DL = ROOT / "benchmarks/downloads"
POOL = ROOT / "original_archive/data/snippets/snippets_552_with_human_ratings.csv"
P313 = ROOT / "original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv"
LOC = ROOT / "benchmarks/snippet_locator.csv"
CORR = ROOT / "labels_dorn_corrected/snippets_552_with_human_ratings.csv"
FEATS = ["mean_rating", "lines", "nonempty_lines", "chars", "max_line_len", "mean_nonempty_line_len"]
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def norm(b: bytes):
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return t.replace("\r\n", "\n").replace("\r", "\n")


def sha(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def length_features(t: str) -> dict:
    lines = t.rstrip("\n").split("\n") if t.strip() else []
    ne = [l for l in lines if l.strip()]
    return {"lines": len(lines), "nonempty_lines": len(ne), "chars": len(t),
            "max_line_len": max((len(l) for l in lines), default=0),
            "mean_nonempty_line_len": float(np.mean([len(l) for l in ne])) if ne else 0.0}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for rank, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[k]))
        out[k] = run
    return out


def best_threshold(x, y):
    """Best single-threshold classification accuracy of kept (y=1) from feature x, either direction."""
    xs = np.unique(x)
    best = (0.0, None, None)
    for t in np.concatenate([xs, [xs.max() + 1]]):
        for direction in ("kept_if_below", "kept_if_at_or_above"):
            pred = x < t if direction == "kept_if_below" else x >= t
            acc = (pred == y).mean()
            if acc > best[0]:
                best = (acc, float(t), direction)
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("E14 A14 (exploratory/post hoc): snippet-pool provenance; no code text is written")
    pool = pd.read_csv(POOL)
    pool["h"] = pool.raw_code.map(lambda s: sha(str(s)))
    p313 = pd.read_csv(P313)[["rq0_id", "snippet_id", "dataset_name"]]
    loc = pd.read_csv(LOC)
    corr = pd.read_csv(CORR).set_index("rq0_id").human_mean_score

    zbw = zipfile.ZipFile(DL / "DatasetBW.zip")
    zd = zipfile.ZipFile(DL / "DatasetDorn.zip")
    zs = zipfile.ZipFile(DL / "Dataset.zip")
    buse_r = pd.read_csv(io.BytesIO(zbw.read("oracle.csv")), header=None).iloc[:, 2:].apply(pd.to_numeric, errors="coerce").to_numpy()
    dorn_r = pd.read_csv(io.BytesIO(zd.read("dataset/scores/java.csv")), header=None).iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy()
    scal_df = pd.read_csv(io.BytesIO(zs.read("Dataset/scores.csv")))
    specs = []
    for k in range(1, 101):
        specs.append(("Buse", "java", zbw, f"snippets/{k}.jsnp", k, buse_r[:, k - 1]))
    for k in range(101, 222):
        specs.append(("Dorn", "java", zd, f"dataset/snippets/java/{k}.jsnp", k, dorn_r[:, k - 101]))
    for k in range(1, 201):
        specs.append(("Scalabrino", "java", zs, f"Dataset/Snippets/{k}.jsnp", k,
                      pd.to_numeric(scal_df[f"Snippet{k}"], errors="coerce").to_numpy()))
    names = {z: set(z.namelist()) for z in (zbw, zd, zs)}
    rows = []
    for bench, lang, z, entry, k, ratings in specs:
        assert entry in names[z], entry
        t = norm(z.read(entry))
        r = ratings[~np.isnan(ratings)]
        rec = {"benchmark": bench, "language": lang, "archive_entry": entry, "file_number": k,
               "utf8_ok": t is not None, "n_ratings": len(r),
               "mean_rating": r.mean() if len(r) else np.nan, "sd_rating": r.std(ddof=1) if len(r) > 1 else np.nan}
        if t is not None:
            rec["code_sha256"] = sha(t)
            rec["ws_norm_sha256"] = sha(re.sub(r"\s+", " ", t).strip())
            rec.update(length_features(t))
        rows.append(rec)
    a = pd.DataFrame(rows)
    # kept by hash
    pj = pool[pool.language == "java"]
    hmap = {(r.dataset_name, r.h): r.rq0_id for r in pj.itertuples()}
    a["rq0_id"] = [hmap.get((b, h)) for b, h in zip(a.benchmark, a.code_sha256)]
    a["kept"] = a.rq0_id.notna()
    # cross-check with file numbers
    chk = a[a.kept].merge(p313, on="rq0_id")
    num_ok = (chk.snippet_id == chk.file_number).all() and (chk.dataset_name == chk.benchmark).all()
    lj = loc[loc.language == "java"].set_index("rq0_id")
    loc_ok = all(lj.loc[r.rq0_id, "entry"] == r.archive_entry for r in a[a.kept].itertuples())
    log(f"kept by text hash: {a.groupby('benchmark').kept.agg(['sum', 'count']).to_dict('index')}; "
        f"pool Java snippets matched {a.kept.sum()}/{len(pj)}; file number = pooled_313 snippet_id: {num_ok}; "
        f"archive entry = snippet_locator entry: {loc_ok}")
    assert a.kept.sum() == len(pj) == 313 and num_ok and loc_ok
    # rating check against the corrected pool means
    k = a[a.kept]
    dev = np.abs(k.mean_rating.to_numpy() - corr.loc[k.rq0_id].to_numpy())
    log(f"archive mean rating = corrected pool mean for {(dev < 1e-5).sum()}/{len(k)} kept Java snippets (max |dev| {dev.max():.2g})")
    # duplicates
    for col, tag in (("code_sha256", "exact"), ("ws_norm_sha256", "ws")):
        grp = a.groupby(col).file_number.transform("size")
        a[f"{tag}_dup_size"] = grp
        a[f"{tag}_dup_group"] = a.groupby(col).ngroup().where(grp > 1)
        a[f"{tag}_dup_has_kept_member"] = a.groupby(col).kept.transform("any") & (grp > 1)
        a[f"{tag}_dup_cross_benchmark"] = a.groupby(col).benchmark.transform("nunique") > 1
    a["drop_explained_by_duplicate_of_kept"] = ~a.kept & a.ws_dup_has_kept_member
    out_cols = ["benchmark", "language", "archive_entry", "file_number", "kept", "rq0_id", "utf8_ok", "n_ratings",
                "mean_rating", "sd_rating"] + FEATS[1:] + ["exact_dup_size", "exact_dup_group", "ws_dup_size",
                "ws_dup_group", "ws_dup_cross_benchmark", "drop_explained_by_duplicate_of_kept"]
    a[out_cols].to_csv(OUT / "archive_snippets_kept_dropped.csv", index=False)

    # Python / CUDA completeness
    for lang, n_arch in (("python", sum(1 for x in names[zd] if x.startswith("dataset/snippets/python/") and x.endswith(".jsnp"))),
                         ("cuda", sum(1 for x in names[zd] if x.startswith("dataset/snippets/cuda/") and x.endswith(".jsnp")))):
        log(f"Dorn {lang}: archive {n_arch} snippets, pool {int((pool.language == lang).sum())}")

    # rule search and kept vs dropped summary
    summ, rules = [], []
    for bench, g in a.groupby("benchmark", sort=False):
        y = g.kept.to_numpy()
        rules.append({"benchmark": bench, "rule": "undecodable text", "n_dropped": int((~y).sum()),
                      "dropped_matching": int((~g.utf8_ok[~y]).sum()), "kept_matching": int((~g.utf8_ok[y]).sum())})
        rules.append({"benchmark": bench, "rule": "no rating", "n_dropped": int((~y).sum()),
                      "dropped_matching": int((g.n_ratings[~y] == 0).sum()), "kept_matching": int((g.n_ratings[y] == 0).sum())})
        rules.append({"benchmark": bench, "rule": "whitespace-normalised duplicate of a kept snippet",
                      "n_dropped": int((~y).sum()), "dropped_matching": int(g.drop_explained_by_duplicate_of_kept.sum()),
                      "kept_matching": 0})
        rules.append({"benchmark": bench, "rule": "member of any exact / ws duplicate group",
                      "n_dropped": int((~y).sum()), "dropped_matching": int((g.ws_dup_size[~y] > 1).sum()),
                      "kept_matching": int((g.ws_dup_size[y] > 1).sum())})
        for f in FEATS + ["n_ratings", "file_number"]:
            x = g[f].to_numpy(float)
            acc, t, d = best_threshold(x, y)
            rules.append({"benchmark": bench, "rule": f"single threshold on {f}", "n_dropped": int((~y).sum()),
                          "best_split_accuracy": acc, "threshold": t, "direction": d,
                          "majority_baseline": max(y.mean(), 1 - y.mean()), "exact_separation": acc == 1.0})
        for f in FEATS + ["n_ratings", "sd_rating"]:
            xk, xd = g[f][y].dropna().to_numpy(float), g[f][~y].dropna().to_numpy(float)
            rec = {"benchmark": bench, "feature": f, "n_kept": len(xk), "n_dropped": len(xd)}
            for tag, x in (("kept", xk), ("dropped", xd)):
                if len(x):
                    q1, med, q3 = np.percentile(x, [25, 50, 75])
                    rec.update({f"{tag}_mean": x.mean(), f"{tag}_sd": x.std(ddof=1) if len(x) > 1 else np.nan,
                                f"{tag}_median": med, f"{tag}_q1": q1, f"{tag}_q3": q3,
                                f"{tag}_min": x.min(), f"{tag}_max": x.max()})
            if len(xk) and len(xd) >= 1:
                rec["mannwhitney_p"] = mannwhitneyu(xk, xd, alternative="two-sided").pvalue
                sp = np.sqrt(((len(xk) - 1) * xk.var(ddof=1) + (len(xd) - 1) * (xd.var(ddof=1) if len(xd) > 1 else 0))
                             / max(len(xk) + len(xd) - 2, 1))
                rec["std_mean_diff_kept_minus_dropped"] = (xk.mean() - xd.mean()) / sp if sp > 0 else np.nan
            summ.append(rec)
    summ = pd.DataFrame(summ)
    for bench in summ.benchmark.unique():
        m = (summ.benchmark == bench) & summ.mannwhitney_p.notna()
        summ.loc[m, "holm_p_within_benchmark"] = holm(summ.loc[m, "mannwhitney_p"])
    summ.to_csv(OUT / "kept_vs_dropped_summary.csv", index=False)
    rules = pd.DataFrame(rules)
    rules.to_csv(OUT / "inclusion_rule_search.csv", index=False)

    # pool composition
    comp = pd.DataFrame([{"benchmark": "Buse", "language": "java"}, {"benchmark": "Dorn", "language": "java"},
                         {"benchmark": "Scalabrino", "language": "java"}, {"benchmark": "Dorn", "language": "python"},
                         {"benchmark": "Dorn", "language": "cuda"}])
    comp["archive_snippets"] = [100, 121, 200,
                                sum(1 for x in names[zd] if x.startswith("dataset/snippets/python/") and x.endswith(".jsnp")),
                                sum(1 for x in names[zd] if x.startswith("dataset/snippets/cuda/") and x.endswith(".jsnp"))]
    comp["kept"] = [int(a[a.benchmark == b].kept.sum()) for b in ("Buse", "Dorn", "Scalabrino")] + \
                   [int((pool.language == "python").sum()), int((pool.language == "cuda").sum())]
    comp["dropped"] = comp.archive_snippets - comp.kept
    comp["n_raters_in_matrix"] = [buse_r.shape[0], dorn_r.shape[0], len(scal_df), np.nan, np.nan]
    comp["inclusion_rule"] = ["unknown (no selection script found; see inclusion_rule_search.csv)"] * 3 + ["all archive snippets"] * 2
    comp.to_csv(OUT / "pool_composition.csv", index=False)

    log("\n== pool composition")
    log(comp.to_string(index=False))
    log("\n== inclusion-rule search (rules with any match, and best single thresholds)")
    for r in rules.itertuples():
        if r.rule.startswith("single threshold"):
            log(f"{r.benchmark:10s} {r.rule:42s} best split acc {r.best_split_accuracy:.3f} (majority "
                f"{r.majority_baseline:.3f}) exact={r.exact_separation}")
        else:
            log(f"{r.benchmark:10s} {r.rule:50s} dropped matching {r.dropped_matching}/{r.n_dropped}; kept matching {r.kept_matching}")
    log("\n== kept vs dropped (mean [median] ; Mann-Whitney p, Holm within benchmark)")
    for r in summ.itertuples():
        log(f"{r.benchmark:10s} {r.feature:24s} kept n {r.n_kept:3d} {r.kept_mean:8.2f} [{r.kept_median:7.2f}] | dropped n "
            f"{r.n_dropped:3d} {getattr(r, 'dropped_mean', np.nan):8.2f} [{getattr(r, 'dropped_median', np.nan):7.2f}] | "
            f"p {getattr(r, 'mannwhitney_p', np.nan):.3g} Holm {getattr(r, 'holm_p_within_benchmark', np.nan):.3g} "
            f"SMD {getattr(r, 'std_mean_diff_kept_minus_dropped', np.nan):+.2f}")
    exact_rules = rules[rules.get("exact_separation", pd.Series(False, index=rules.index)).fillna(False).astype(bool)]
    log(f"\nsingle-feature exact separations found: {len(exact_rules)}"
        + ("" if exact_rules.empty else "\n" + exact_rules.to_string(index=False)))
    log("\nA14_OK")
    (OUT / "validation.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
