#!/usr/bin/env python3
"""Cross-check of the refit E3 forest (Java, source route) against the Dorn-Java refits on the realigned labels.
 1. forest_dornfix/ Java source predictions vs results/dorn_java_realign/tables/baselines_java_oof_snippet_scores.csv
    (random_forest_regressor, corrected_realigned) and vs tables/prelim_java_snippet_scores_corrected.csv
    (random_forest_regressor, input source); the archived forest/ vs the original_misaligned scores.
 2. Diagnostic: the same forest refit here on the archived feature table with two target variants
    A = only the 90 Dorn-Java z replaced (as e3_forest.py --java-target and prelim_01_java_ml.py),
    B = all 313 z taken from the corrected 552-snippet file (as baselines_java_refit.py).
Report only; nothing is forced.  Writes analysis_supplement_dornfix_rf/dornfix_rf_crosscheck.log."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../../.."))  # package root
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

RUN = Path(__file__).resolve().parents[2]
X = Path(_REPRO_ROOT + "")
OCT = X / "results/dorn_java_realign"
FB = X / "original_archive/data/features_and_baseline_predictions/java"
CORR = X / "labels_dorn_corrected/snippets_552_with_human_ratings.csv"
T = "human_score_z_within_dataset"
out = [f"sklearn {sklearn.__version__}"]


def e3_java_source(folder):
    p = pd.read_csv(RUN / folder / "snippet_predictions.csv")
    p = p[(p.route == "source") & (p.variant == "archived_call") & (p.language == "java")]
    spread = p.groupby("snippet").predicted_score.agg(lambda v: v.max() - v.min()).max()
    return p[p.repeat == 1].set_index("snippet").predicted_score, float(spread)


def cmp(a, b, name):
    common = a.index.intersection(b.index)
    d = (a.reindex(common) - b.reindex(common)).abs()
    out.append(f"{name}: {len(common)} Java snippets, max |diff| {d.max():.3g}, >1e-12: {int((d > 1e-12).sum())}, "
               f">1e-6: {int((d > 1e-6).sum())}")
    return d


new, sp_new = e3_java_source("forest_dornfix")
old, sp_old = e3_java_source("forest")
out.append(f"E3 Java source predictions: {len(new)} snippets; spread over the 3 repeats: refit {sp_new:.2e}, archived {sp_old:.2e}")
oct_ = pd.read_csv(OCT / "tables/baselines_java_oof_snippet_scores.csv")
oct_ = oct_[oct_.model == "random_forest_regressor"]
oct_new = oct_[oct_.labels == "corrected_realigned"].set_index("rq0_id").predicted_score
oct_old = oct_[oct_.labels == "original_misaligned"].set_index("rq0_id").predicted_score
pre = pd.read_csv(OCT / "tables/prelim_java_snippet_scores_corrected.csv")
pre = pre[(pre.model == "random_forest_regressor") & (pre.input == "source")].set_index("rq0_id").score
cmp(old, oct_old, "archived forest/ vs realigned baselines original_misaligned RF")
d1 = cmp(new, oct_new, "refit forest_dornfix/ vs realigned baselines corrected_realigned RF (baselines_java_refit.py)")
cmp(new, pre, "refit forest_dornfix/ vs realigned prelim corrected RF source (prelim_01_java_ml.py)")

# ------------------------------------------------------------------ diagnostic refit on the archived feature table
ds = pd.read_csv(FB / "pooled_313_processed.csv"); fe = pd.read_csv(FB / "features_313.csv")
cols = [c for c in fe.columns if c.startswith("feature_")]
src = ds.merge(fe, on=["rq0_id", "dataset_name"], how="inner")
corr = pd.read_csv(CORR).set_index("rq0_id")[T]
dorn = src.dataset_name.eq("Dorn")
A = src.copy(); A.loc[dorn, T] = A.loc[dorn, "rq0_id"].map(corr).to_numpy()
B = src.copy(); B[T] = B.rq0_id.map(corr).to_numpy()
out.append(f"target variants: A changes {int((A[T] != src[T]).sum())} rows (all Dorn), B changes {int((B[T] != src[T]).sum())} rows "
           f"({int(((B[T] != src[T]) & ~dorn).sum())} non-Dorn, max |non-Dorn change| {float((B[T] - src[T])[~dorn].abs().max()):.2e})")
sp = pd.read_csv(FB / "split_assignments.csv"); sp = sp[(sp.split_type == "pooled_stratified_5fold") & (sp.seed == 42)]


def refit(frame):
    pred = {}
    for sid in sorted(sp.split_id.unique()):
        s = sp[sp.split_id == sid]; tr = set(s[s.role == "train"].rq0_id); te = set(s[s.role == "test"].rq0_id)
        m = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1, min_samples_leaf=2))])
        t = frame[frame.rq0_id.isin(tr)]; m.fit(t[cols], t[T].astype(float))
        u = frame[frame.rq0_id.isin(te)]; pred.update(dict(zip(u.rq0_id, m.predict(u[cols]))))
    return pd.Series(pred)


pa, pb = refit(A), refit(B)
cmp(pa, new, "diagnostic A (Dorn-only) vs refit forest_dornfix/")
cmp(pa, pre, "diagnostic A (Dorn-only) vs realigned prelim corrected RF source")
cmp(pb, oct_new, "diagnostic B (all 313 from the 552 file) vs realigned baselines corrected RF")
cmp(pa, pb, "diagnostic A vs B")
# effect on the E3 pair-level forest accuracy (source route, Java kept pairs) of using B instead of A
pl = pd.read_csv(RUN / "analysis_plus_dornfix/pair_level.csv")
pj = pl[(pl.language == "java")].drop_duplicates("pair")
def acc(sc):
    dx = pj.X.map(sc).to_numpy() - pj.Y.map(sc).to_numpy()
    ch = np.where(dx > 0, pj.X, pj.Y); ok = ~np.isnan(dx) & (dx != 0)
    return int((ok & (ch == pj.human_preference.to_numpy())).sum()), len(pj)
out.append(f"E3 Java kept pairs, source-route forest pair accuracy (correct/N): refit forest_dornfix {acc(new)}, "
           f"variant B {acc(pb)}, realigned baselines corrected RF {acc(oct_new)}")
print("\n".join(out))
(RUN / "analysis_supplement_dornfix_rf" / "dornfix_rf_crosscheck.log").write_text("\n".join(out) + "\n")
print("RF_CROSSCHECK_DONE")
