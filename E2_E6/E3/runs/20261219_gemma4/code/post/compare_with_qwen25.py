#!/usr/bin/env python3
"""E3: descriptive comparison of two judges' runs on the same 900 pairs (protocol of run 20261219_gemma4, section 6).

Per route (image, source, rapid, easy, easy_pre, self, self_strip, tess) and language (java, python, cuda, equal-weight
mean): the two runs' K/N, V/N, K/V, K/N + (1 - V/N)/2 and order-averaged-logit accuracy side by side with their own
95% intervals as written by each run's analysis (<folder>/summary.csv), and the paired difference (this run minus
the other run) with a 95% percentile interval.

The paired interval uses the bootstrap weights of the analysis itself: the code below rebuilds them exactly as
e3_analyze.py does (pairs in jobs.csv order restricted to the analysed pair set; per language, in the order java,
python, cuda, stats.pair_weights over whitespace-normalised source groups from one numpy Generator seeded with
stats.SEED = 20261216; stats.B = 10,000 replicates), and the per-route point estimates and replicates are computed with
the same formulas (pair means over repeats; stats.wmean; K/V as the ratio of weighted sums). Both runs share the pair
set, so one weight matrix serves both and the difference of the replicates is the paired bootstrap. Before anything is
written, the recomputed points and intervals of each run are checked against that run's summary.csv.
Descriptive only: no p-value, no test family.

usage: compare_with_qwen25.py [--run DIR] [--ref NAME|DIR] [--folder analysis_plus] [--ref-folder F] [--out DIR]
  --run  the run compared (default: the run this script belongs to, code/post/ -> run folder)
  --ref  the other judge's run (default 20261216_main = Qwen2.5-VL-7B); a run name next to --run or a path
Writes <out>/side_by_side.csv (run_* = --run, ref_* = --ref), <out>/compare.log, <out>/compare_meta.json; prints COMPARE_OK or COMPARE_FAIL.
Default out: <run>/comparison_vs_<ref name>/<folder>/. Never writes into run 20261216_main."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../../.."))  # package root

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve()
RUNS_REAL = Path(_REPRO_ROOT + "/E2_E6/E3/runs")
COMMON = Path(_REPRO_ROOT + "/E2_E6/common")
sys.path.insert(0, str(COMMON))
import stats  # noqa: E402

ROUTES = ["image", "source", "rapid", "easy", "easy_pre", "self", "self_strip", "tess"]
LANGS = ["java", "python", "cuda"]
MEASURES = ["K_over_N", "V_over_N", "K_over_V", "random_completion", "logit_accuracy"]
TOL = 1e-9   # percentage points; summary.csv stores full float precision


def run_dir(x: str, base: Path) -> Path:
    """a path, or a run name next to the compared run, else in the E3 runs folder"""
    p = Path(x)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return (base / x).resolve() if (base / x).exists() else (RUNS_REAL / x).resolve()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(HERE.parents[2]))
    ap.add_argument("--ref", default="20261216_main")
    ap.add_argument("--folder", default="analysis_plus")
    ap.add_argument("--ref-folder", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reps", type=int, default=stats.B)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    ref = run_dir(a.ref, run.parent)
    rf = a.ref_folder or a.folder
    out = Path(a.out).resolve() if a.out else run / f"comparison_vs_{ref.name}" / a.folder
    for forbidden in (RUNS_REAL / "20261216_main", ref):
        if out == forbidden.resolve() or forbidden.resolve() in out.parents:
            sys.exit(f"COMPARE_FAIL refusing to write into {forbidden}")
    log = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.append(s)

    # E3 folder (jobs.csv) is two levels above the run folder, as in e3_analyze.py (E3 = RUN.parents[1])
    E3 = run.parents[1]
    say(f"run {run} [{a.folder}]  vs  ref {ref} [{rf}]  jobs {E3 / 'jobs.csv'}")
    T = {"run": pd.read_csv(run / a.folder / "pair_level.csv"), "ref": pd.read_csv(ref / rf / "pair_level.csv")}
    S = {"run": pd.read_csv(run / a.folder / "summary.csv"), "ref": pd.read_csv(ref / rf / "summary.csv")}
    fails = []

    # ------------------------------------------------------------ same design: keys and pair attributes
    key = ["repeat", "route", "pair"]
    kr, kf = set(map(tuple, T["run"][key].to_numpy())), set(map(tuple, T["ref"][key].to_numpy()))
    if kr != kf:
        fails.append("pair_level keys differ")
        say(f"FAIL (repeat, route, pair) keys differ: only in run {len(kr - kf)}, only in ref {len(kf - kr)}")
    attr = ["pair", "language", "X", "Y", "human_preference", "difficulty"]
    pa = {k: T[k].drop_duplicates("pair")[attr].set_index("pair").sort_index() for k in T}
    if not pa["run"].equals(pa["ref"]):
        fails.append("pair attributes differ")
        say("FAIL pair attributes (language, X, Y, human_preference, difficulty) differ between the runs")
    routes = [r for r in ROUTES if r in set(T["run"].route) and r in set(T["ref"].route)]
    other = (set(T["run"].route) | set(T["ref"].route)) - set(routes)
    if other:
        fails.append(f"routes not in both: {sorted(other)}")
    say(f"routes {routes}; pairs {len(pa['run'])}; rows run {len(T['run'])} ref {len(T['ref'])}")

    # ------------------------------------------------------------ bootstrap weights exactly as e3_analyze.py
    jobs = list(csv.DictReader(open(E3 / "jobs.csv")))
    pairs = [{"pair": j["pair"], "language": j["language"], "X": j["first"], "Y": j["second"]}
             for j in jobs if j["route"] == "image" and j["order"] == "AB"]
    present = set(T["run"].pair)
    use_pairs = [p for p in pairs if p["pair"] in present]
    clusters = stats.snippet_clusters()
    rng = np.random.default_rng(stats.SEED)
    W, idx = {}, {}
    for lang in LANGS:
        ps = [p for p in use_pairs if p["language"] == lang]
        idx[lang] = [p["pair"] for p in ps]
        ci_ = np.array([clusters[p["X"]] for p in ps]); cj_ = np.array([clusters[p["Y"]] for p in ps])
        W[lang] = stats.pair_weights(ci_, cj_, rng, a.reps) if ps else None

    def estimates(pl: pd.DataFrame, ro: str):
        """-> {measure: (point dict, replicate dict)} for one route, formulas of e3_analyze.py."""
        pm = pl[pl.route == ro].groupby("pair").agg(acc=("accepted", "mean"), K=("K", "mean"),
                                                    lc=("logit_correct", "mean"))
        res = {}
        for m, col in (("K_over_N", "K"), ("V_over_N", "acc"), ("logit_accuracy", "lc")):
            pt, bs = {}, {}
            for lang in LANGS:
                v = pm[col].reindex(idx[lang]).to_numpy(dtype=float)
                pt[lang] = np.nanmean(v) if (~np.isnan(v)).any() else np.nan
                bs[lang] = stats.wmean(v, W[lang])
            pt["mean"] = float(np.mean([pt[l] for l in LANGS])); bs["mean"] = np.mean([bs[l] for l in LANGS], axis=0)
            res[m] = (pt, bs)
        pt, bs = {}, {}
        for lang in LANGS:
            k = pm["K"].reindex(idx[lang]).to_numpy(dtype=float)
            ac = pm["acc"].reindex(idx[lang]).to_numpy(dtype=float)
            ok = ~np.isnan(k)
            pt[lang] = k[ok].sum() / ac[ok].sum() if ac[ok].sum() else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                bs[lang] = (W[lang][:, ok] @ k[ok]) / (W[lang][:, ok] @ ac[ok])
        pt["mean"] = float(np.mean([pt[l] for l in LANGS])); bs["mean"] = np.mean([bs[l] for l in LANGS], axis=0)
        res["K_over_V"] = (pt, bs)
        kp, kb = res["K_over_N"]; vp, vb = res["V_over_N"]
        res["random_completion"] = ({l: kp[l] + (1 - vp[l]) / 2 for l in kp}, {l: kb[l] + (1 - vb[l]) / 2 for l in kb})
        return res

    rows, selfdev = [], {"run": 0.0, "ref": 0.0}
    for ro in routes:
        E = {k: estimates(T[k], ro) for k in T}
        for lang in LANGS + ["mean"]:
            for m in MEASURES:
                row = {"route": ro, "language": lang, "measure": m}
                for k, lab in (("run", "run"), ("ref", "ref")):
                    s = S[k][(S[k].route == ro) & (S[k].language == lang)]
                    if len(s) != 1:
                        fails.append(f"{k} summary row {ro}/{lang}"); continue
                    s = s.iloc[0]
                    pt, bs = E[k][m][0][lang], E[k][m][1][lang]
                    lo, hi = stats.ci(bs)
                    for x, y in ((100 * pt, s[m]), (100 * lo, s[m + "_lo"]), (100 * hi, s[m + "_hi"])):
                        if np.isnan(x) or np.isnan(y):
                            selfdev[k] = selfdev[k] if (np.isnan(x) and np.isnan(y)) else np.inf
                        else:
                            selfdev[k] = max(selfdev[k], abs(x - y))
                    row["N_pairs"] = int(s["N_pairs"])
                    row.update({lab: s[m], lab + "_lo": s[m + "_lo"], lab + "_hi": s[m + "_hi"]})
                db = E["run"][m][1][lang] - E["ref"][m][1][lang]
                dl, dh = stats.ci(db)
                row.update({"diff_pp": 100 * (E["run"][m][0][lang] - E["ref"][m][0][lang]),
                            "diff_lo": 100 * dl, "diff_hi": 100 * dh})
                rows.append(row)
    for k in selfdev:
        ok = selfdev[k] <= TOL
        say(f"{'ok  ' if ok else 'FAIL'} recomputed points and 95% intervals equal the {k} run's summary.csv: "
            f"max |dev| {selfdev[k]:.3g} pp")
        if not ok:
            fails.append(f"self-check {k}")
    df = pd.DataFrame(rows)
    df = df.rename(columns={"run": "run_value", "ref": "ref_value"})
    df.insert(0, "run_name", run.name); df.insert(1, "ref_name", ref.name)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "side_by_side.csv", index=False)
    pd.set_option("display.width", 250)
    for m in MEASURES:
        say(f"\n== {m} (%), equal-weight language mean; diff = {run.name} - {ref.name} (pp), 95% paired interval ==")
        say(df[(df.language == "mean") & (df.measure == m)].drop(columns=["run_name", "ref_name", "language", "measure"])
            .round(2).to_string(index=False))
    meta = {"run": str(run), "folder": a.folder, "ref": str(ref), "ref_folder": rf, "seed": stats.SEED, "reps": a.reps,
            "pairs": len(use_pairs), "routes": routes,
            "inputs_sha256": {str(run / a.folder / "pair_level.csv"): sha(run / a.folder / "pair_level.csv"),
                              str(ref / rf / "pair_level.csv"): sha(ref / rf / "pair_level.csv"),
                              str(run / a.folder / "summary.csv"): sha(run / a.folder / "summary.csv"),
                              str(ref / rf / "summary.csv"): sha(ref / rf / "summary.csv")},
            "code_sha256": sha(HERE), "self_check_max_dev_pp": selfdev, "fails": fails}
    (out / "compare_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    say("COMPARE_OK" if not fails else f"COMPARE_FAIL {fails}")
    (out / "compare.log").write_text("\n".join(log) + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
