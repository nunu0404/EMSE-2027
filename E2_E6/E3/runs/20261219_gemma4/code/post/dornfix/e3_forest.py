#!/usr/bin/env python3
"""E3: archived source-feature forest applied to source and to the four transcript routes.

  e3_forest.py check                 -> refit and compare with archived predictions (no E3 data)
  e3_forest.py run [--raw DIR]       -> forest/snippet_predictions.csv, forest/timing.csv, ...

The forest is refitted exactly as archived (same rows, order, folds, seed) on SOURCE features
only and never retrained on transcripts.  The scoring key is not opened here.

dornfix copy (2026-12-19): one added option, --java-target FILE (a 552-snippet table with rq0_id and
human_score_z_within_dataset).  The 90 Dorn-Java rows of the pooled Java training table take their target from FILE
(by rq0_id); every other row keeps the archived target bits (asserted equal to FILE within 1e-12).  Without the option
the behaviour is the archived one.  Rows, order, folds, seed, hyper-parameters and all features are unchanged.
--out has no default so that existing output folders are never written.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../../../.."))  # package root

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[3]   # dornfix: script lives in code/post/dornfix/
E3 = RUN.parents[1]
PKG = Path(_REPRO_ROOT + "/original_archive")
FB = PKG / "data/features_and_baseline_predictions"
OCRD = PKG / "results/preliminary_study/ocr_substitution_frozen_rf"
ROUTES = ["rapid", "easy", "easy_pre", "self"]
TARGET = "human_score_z_within_dataset"
JAVA_TARGET = None   # dornfix: set by --java-target

spec = importlib.util.spec_from_file_location("extract_features",
                                              PKG / "code/00_data_preparation/extract_features.py")
FEAT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FEAT)


def forest():
    return Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1,
                                                     min_samples_leaf=2))])


def training_sets():
    """-> list of dicts(language, fold, train frame (archived row order), test ids, feature cols)."""
    sets = []
    # Java: pooled 313, predefined pooled_stratified_5fold seed 42
    ds = pd.read_csv(FB / "java/pooled_313_processed.csv")
    feats = pd.read_csv(FB / "java/features_313.csv")
    cols = [c for c in feats.columns if c.startswith("feature_")]
    src = ds.merge(feats, on=["rq0_id", "dataset_name"], how="inner")
    if JAVA_TARGET is not None:   # dornfix: Dorn-Java training targets from the given file, nothing else changes
        t = pd.read_csv(JAVA_TARGET, usecols=["rq0_id", TARGET]).set_index("rq0_id")[TARGET]
        dorn = src.dataset_name.eq("Dorn")
        assert int(dorn.sum()) == 90
        assert np.allclose(src.loc[~dorn, TARGET].to_numpy(dtype=float),
                           t.reindex(src.loc[~dorn, "rq0_id"]).to_numpy(dtype=float), atol=1e-12, rtol=0)
        before = src[TARGET].copy()
        src.loc[dorn, TARGET] = t.reindex(src.loc[dorn, "rq0_id"]).to_numpy(dtype=float)
        assert src[TARGET].notna().all()
        print(f"dornfix java target: {int((src[TARGET] != before).sum())} of 90 Dorn-Java targets differ from the "
              f"archived ones; source {JAVA_TARGET}", flush=True)
    splits = pd.read_csv(FB / "java/split_assignments.csv")
    splits = splits[(splits.split_type == "pooled_stratified_5fold") & (splits.seed == 42)]
    for split_id in sorted(splits.split_id.unique()):
        s = splits[splits.split_id == split_id]
        tr, te = set(s[s.role == "train"].rq0_id), set(s[s.role == "test"].rq0_id)
        assert not (tr & te)
        sets.append({"language": "java", "fold": int(s.fold.iloc[0]), "cols": cols,
                     "train": src[src.rq0_id.isin(tr)].copy(), "test_ids": te, "source": src})
    # Python / CUDA: within language, folds from the linear_regression rows of oof_predictions.csv
    snippets = pd.read_csv(FB / "python_cuda/snippets_python_cuda_ocr_run_order.csv")
    sf = pd.read_csv(FB / "python_cuda/source_features_27.csv").rename(columns={"snippet_uid": "rq0_id"})
    cols2 = [c for c in sf.columns if c.startswith("feature_")]
    assert [c for c in cols2] == [c for c in cols], "feature columns differ between languages"
    source = snippets.merge(sf, on=["rq0_id", "dataset_name", "language"], validate="one_to_one")
    folds_all = pd.read_csv(FB / "python_cuda/oof_predictions.csv")
    folds_all = folds_all[folds_all.model.eq("linear_regression")]
    for language in ("python", "cuda"):
        folds = folds_all[folds_all.language.eq(language)].set_index("snippet_uid").fold
        for fold in sorted(folds.unique()):
            te = set(folds[folds.eq(fold)].index)
            train = source[source.language.eq(language) & ~source.rq0_id.isin(te)].copy()
            sets.append({"language": language, "fold": int(fold), "cols": cols2, "train": train,
                         "test_ids": te, "source": source[source.language.eq(language)]})
    return sets


def fit_all(sets):
    t0 = time.perf_counter()
    for s in sets:
        a = time.perf_counter()
        s["model"] = forest().fit(s["train"][s["cols"]], s["train"][TARGET].astype(float))
        s["fit_s"] = time.perf_counter() - a
    return time.perf_counter() - t0


def leakage_check(sets):
    """No test snippet, nor a snippet with the same whitespace-normalised code, in its training fold."""
    sys.path.insert(0, str(E3.parent / "common"))
    import stats as S
    cl = S.snippet_clusters()
    bad_id = bad_group = 0
    for s in sets:
        tr = set(s["train"].rq0_id)
        bad_id += len(tr & s["test_ids"])
        trg = set(cl.reindex(list(tr)).dropna())
        bad_group += sum(1 for t in s["test_ids"] if t in cl.index and cl[t] in trg)
    return {"test_ids_in_own_training_fold": bad_id,
            "test_snippets_with_whitespace_identical_code_in_training_fold": bad_group}


def check(sets, out: Path):
    """Refit vs archived OCR-run predictions (archived wrap-60 OCR features)."""
    res = {}
    # Java
    of = pd.read_csv(OCRD / "ocr_features_all.csv")
    st = pd.read_csv(OCRD / "ocr_classical_snippet_predictions.csv")
    st = st[st.model.eq("random_forest_regressor")]
    dev = []
    for s in [x for x in sets if x["language"] == "java"]:
        for eng, g in of.groupby("ocr_engine"):
            t = g[g.snippet_id.isin(s["test_ids"])]
            pred = pd.Series(s["model"].predict(t[s["cols"]]), index=t.snippet_id.to_numpy())
            ref = st[st.ocr_engine.eq(eng)].set_index("rq0_id").predicted_score.reindex(pred.index)
            dev.append(float((pred - ref).abs().max()))
    res["java_max_abs_dev_vs_archived_ocr_predictions"] = max(dev)
    of = pd.read_csv(OCRD / "python_cuda/ocr_features_all.csv")
    st = pd.read_csv(OCRD / "python_cuda/ocr_classical_snippet_predictions.csv")
    st = st[st.model.eq("random_forest_regressor")]
    for language in ("python", "cuda"):
        dev = []
        for s in [x for x in sets if x["language"] == language]:
            for eng, g in of.groupby("ocr_engine"):
                t = g[g.snippet_id.isin(s["test_ids"])]
                pred = pd.Series(s["model"].predict(t[s["cols"]]), index=t.snippet_id.to_numpy())
                ref = st[st.ocr_engine.eq(eng) & st.language.eq(language)].set_index(
                    "rq0_id").predicted_score.reindex(pred.index)
                dev.append(float((pred - ref).abs().max()))
        res[f"{language}_max_abs_dev_vs_archived_ocr_predictions"] = max(dev)
    # source feature extraction from raw code reproduces the archived feature tables?
    snip = pd.read_csv(PKG / "data/snippets/snippets_552_with_human_ratings.csv",
                       usecols=["rq0_id", "language", "raw_code"]).set_index("rq0_id")
    worst = {"java": 0.0, "python": 0.0, "cuda": 0.0}
    for s in sets:
        if s["fold"] != sorted({x["fold"] for x in sets if x["language"] == s["language"]})[0]:
            continue
        src = s["source"].set_index("rq0_id")
        for sid in src.index:
            f = FEAT.extract_one(snip.raw_code[sid], s["language"])
            d = max(abs(float(f[c.replace("feature_", "")] if c.replace("feature_", "") in f else f[c])
                        - float(src.loc[sid, c])) for c in s["cols"]
                    if not pd.isna(src.loc[sid, c]))
            worst[s["language"]] = max(worst[s["language"]], d)
    res["source_feature_recomputation_max_abs_dev"] = worst
    res["leakage"] = leakage_check(sets)
    import sklearn
    res["sklearn"] = sklearn.__version__
    out.mkdir(parents=True, exist_ok=True)
    (out / "forest_reproduction_check.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return res


def features_of(text: str, cols, language=None) -> list:
    f = FEAT.extract_one(text) if language is None else FEAT.extract_one(text, language)
    return [f[c.replace("feature_", "")] if c.replace("feature_", "") in f else f[c] for c in cols]


def run(sets, raw: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    trans = pd.DataFrame([json.loads(l) for l in open(raw / "transcripts.jsonl")])
    snip = pd.read_csv(PKG / "data/snippets/snippets_552_with_human_ratings.csv",
                       usecols=["rq0_id", "language", "raw_code"]).set_index("rq0_id")
    need = sorted(set(trans.snippet))
    model_of = {}
    for s in sets:
        for sid in s["test_ids"]:
            model_of[sid] = s
    rows = []
    reps = sorted(trans.repeat.unique())

    def score(sid, text, route, rep, variant, language=None, status="ok"):
        s = model_of[sid]
        if status in ("empty", "engine_error"):
            rows.append({"repeat": rep, "route": route, "variant": variant, "snippet": sid,
                         "language": s["language"], "fold": s["fold"], "status": status,
                         "predicted_score": np.nan, "t_features_s": np.nan, "t_predict_s": np.nan})
            return
        a = time.perf_counter()
        x = features_of(text, s["cols"], language)
        b = time.perf_counter()
        pred = float(s["model"].predict(pd.DataFrame([x], columns=s["cols"]))[0])
        c = time.perf_counter()
        rows.append({"repeat": rep, "route": route, "variant": variant, "snippet": sid,
                     "language": s["language"], "fold": s["fold"], "status": status,
                     "predicted_score": pred, "t_features_s": b - a, "t_predict_s": c - b})

    for rep in reps:
        for sid in need:  # source: features re-extracted from raw code (timed), language-aware as archived
            lang = model_of[sid]["language"]
            score(sid, snip.raw_code[sid], "source", rep, "archived_call", language=lang)
        for route in ROUTES:
            g = trans[(trans.repeat == rep) & (trans.route == route)]
            for r in g.itertuples():
                score(r.snippet, r.text, route, rep, "archived_call", None, r.status)
                score(r.snippet, r.text, route, rep, "language_aware", model_of[r.snippet]["language"],
                      r.status)
    pred = pd.DataFrame(rows)
    pred.to_csv(out / "snippet_predictions.csv", index=False)
    # batch prediction timing per fold model (one call for all test rows) for reference
    timing = (pred[pred.status.isin(["ok", "truncated"])]
              .groupby(["repeat", "route", "variant"])
              .agg(n=("snippet", "size"), features_median_s=("t_features_s", "median"),
                   features_p95_s=("t_features_s", lambda v: v.quantile(.95)),
                   predict_median_s=("t_predict_s", "median"),
                   predict_p95_s=("t_predict_s", lambda v: v.quantile(.95)),
                   features_total_s=("t_features_s", "sum"), predict_total_s=("t_predict_s", "sum"))
              .reset_index())
    timing.to_csv(out / "timing.csv", index=False)
    meta = {"fit_seconds_per_fold": {f"{s['language']}_{s['fold']}": round(s["fit_s"], 3) for s in sets},
            "fit_total_s": round(sum(s["fit_s"] for s in sets), 2),
            "note": "prediction timed one snippet per call (forest with n_jobs=-1, as archived)"}
    if JAVA_TARGET is not None:   # dornfix
        meta["dornfix_java_target"] = str(JAVA_TARGET)
    (out / "forest_run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(timing.to_string(index=False))
    print("FOREST_RUN_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "run"])
    ap.add_argument("--raw", type=Path, default=RUN / "raw")
    ap.add_argument("--out", type=Path, required=True)   # dornfix: no default
    ap.add_argument("--routes", default="", help="post hoc: score these transcript routes instead of the frozen four")
    ap.add_argument("--java-target", type=Path, default=None,
                    help="dornfix: 552-snippet table whose human_score_z_within_dataset replaces the 90 Dorn-Java targets")
    a = ap.parse_args()
    JAVA_TARGET = a.java_target
    if a.routes:
        ROUTES = [r for r in a.routes.split(",") if r]
    S_ = training_sets()
    total = fit_all(S_)
    print(f"fitted {len(S_)} fold models in {total:.1f} s")
    check(S_, a.out)
    if a.mode == "run":
        run(S_, a.raw, a.out)
