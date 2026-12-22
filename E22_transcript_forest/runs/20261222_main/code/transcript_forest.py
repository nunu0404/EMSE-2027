#!/usr/bin/env python3
"""The final source forest (RQ3a) applied to transcripts of the code images (E3).  The forest is never trained on transcripts.
Usage: python3 -B code/transcript_forest.py     -> analysis/accuracy.csv, analysis/pair_correctness.csv"""
import importlib.util, itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestRegressor
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; FINAL = EXP / "RQ3a_source_forest/runs/20261222_main"; E3 = EXP / "E2_E6/E3/runs"


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


F = module("final_forest", FINAL / "code/forest.py"); X = module("extract_features", EXP / "original_archive/code/00_data_preparation/extract_features.py")
sys.path.insert(0, str(EXP / "E2_E6/common")); import stats as S
LANGS = list(F.LANGS); SELF = {"Qwen2.5-VL-7B": "20261216_main", "Gemma4-12B": "20261219_gemma4", "Qwen3-VL-8B": "20261220_qwen3"}
ROUTES = [("self", j, r) for j, r in SELF.items()] + [(o, "", "20261216_main") for o in ("tess", "easy_pre", "easy", "rapid")]


def extract(text, cols, lang=None):
    f = X.extract_one(text) if lang is None else X.extract_one(text, lang)
    return [float(f[c.replace("feature_", "")] if c.replace("feature_", "") in f else f[c]) for c in cols]


def pairs883():
    k = pd.read_csv(EXP / "E15_supplement/runs/20261221_main/inputs/pilot883.csv", encoding="utf-8-sig").set_index("protocol_pair_id")
    k["gold"] = F.pair_table().set_index("protocol_pair_id").human_preference.reindex(k.index); assert len(k) == 883 and k.gold.notna().all()
    return pd.concat([k[k.language == l].sort_index() for l in LANGS])


def transcripts(run, route):
    """repeat -> snippet -> text, or None for an empty transcript or an engine error"""
    t = pd.DataFrame([json.loads(l) for d in ("raw", "raw_tess") for l in open(E3 / run / d / "transcripts.jsonl")]); t = t[t.route == route]
    return {int(r): {q.snippet: None if q.status in ("empty", "engine_error") else q.text for q in g.drop_duplicates("snippet").itertuples()} for r, g in t.groupby("repeat")}


def fit(job):
    train, x, y = job
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=1).fit(x.loc[train].to_numpy(), y.loc[train].to_numpy())


if __name__ == "__main__":
    s = F.snippets(); x = F.features(s.index); fold = F.folds(s).set_index("rq0_id").fold; y = s[F.TARGET].astype(float); cols = list(x.columns); K = pairs883(); n = len(K)
    names = [(l, u, v) for l in LANGS for u, v in itertools.combinations_with_replacement(range(5), 2)]
    with ProcessPoolExecutor(int(os.environ.get("NP", min(8, os.cpu_count())))) as ex:
        model = dict(zip(names, ex.map(fit, [([i for i in s.index if s.language[i] == l and fold[i] not in (u, v)], x, y) for l, u, v in names])))
    key = [(q.language, *sorted((int(fold[q.snippet_i]), int(fold[q.snippet_j])))) for q in K.itertuples()]

    def outcome(vec):
        """vec: snippet -> features or None.  Both snippets of a pair are scored by the model trained without either fold.  An unscorable pair or a tie is wrong."""
        sc = {"snippet_i": np.full(n, np.nan), "snippet_j": np.full(n, np.nan)}
        for k in set(key):
            at = [t for t, c in enumerate(key) if c == k]
            for col, a in sc.items():
                g = [t for t in at if vec.get(K[col].iloc[t]) is not None]
                if g: a[g] = model[k].predict(np.array([vec[K[col].iloc[t]] for t in g], float))
        si, sj = sc.values(); scorable = ~np.isnan(si) & ~np.isnan(sj)
        return (scorable & (si != sj) & (np.where(si > sj, K.snippet_i, K.snippet_j) == K.gold.to_numpy())).astype(float), scorable

    src, _ = outcome({i: x.loc[i].tolist() for i in s.index}); stored = pd.read_csv(FINAL / "analysis/pair_predictions.csv").set_index("protocol_pair_id").reindex(K.index).forest_correct.to_numpy()
    assert (src == stored).all(); print("source: all 883 pairs as in RQ3a_source_forest | scikit-learn", sklearn.__version__)
    dev = max(np.abs(np.array(extract(s.raw_code[i], cols, s.language[i])) - x.loc[i].to_numpy()).max() for i in s.index); assert dev < 1e-9; print("features extracted again from the source: equal to the archived ones (largest deviation below 1e-9)")
    cl = S.snippet_clusters(); rng = np.random.default_rng(S.SEED); J = [(K.language == l).to_numpy() for l in LANGS]
    W = [S.pair_weights(cl[K.snippet_i[j]].to_numpy(), cl[K.snippet_j[j]].to_numpy(), rng) for j in J]

    def estimate(v):
        p = [v[j].mean() for j in J]; b = [(w @ v[j]) / w.sum(1) for w, j in zip(W, J)]
        return p + [np.mean(p)], b + [np.mean(b, axis=0)]

    p0, b0 = estimate(src); rows, wide = [], {"source": src}

    def add(route, judge, feat, v, scorable):
        p, b = estimate(v)
        for t, l in enumerate(LANGS + ["language_mean"]):
            j = J[t] if t < 3 else np.ones(n, bool); lo, hi = np.percentile(100 * b[t], [2.5, 97.5]); r = dict(route=route, judge=judge, features=feat, language=l, pairs=int(j.sum()), scorable_pairs=int(scorable[j].sum()), correct_pairs=int(v[j].sum()), accuracy=100 * p[t], ci_low=lo, ci_high=hi)
            if route != "source": lo, hi = np.percentile(100 * (b[t] - b0[t]), [2.5, 97.5]); r.update(minus_source=100 * (p[t] - p0[t]), minus_source_ci_low=lo, minus_source_ci_high=hi)
            rows.append(r)

    add("source", "", "archived", src, np.ones(n, bool)); need = set(K.snippet_i) | set(K.snippet_j)
    for route, judge, run in ROUTES:
        T = transcripts(run, route)
        for feat in ("archived_call", "language_aware"):
            res = {}
            for rep, t in T.items(): assert need <= set(t); res[rep] = outcome({i: None if t[i] is None else extract(t[i], cols, s.language[i] if feat == "language_aware" else None) for i in need})
            add(route, judge, feat, *res[1]); wide[f"{route}|{judge}|{feat}"] = res[1][0]
            print(route, judge, feat, "| pairs with another result than repeat 1:", ", ".join(f"repeat {r}: {int((res[r][0] != res[1][0]).sum())}" for r in res if r != 1))
    out = RUN / "analysis"; out.mkdir(exist_ok=True); d = pd.DataFrame(rows); d.to_csv(out / "accuracy.csv", index=False, float_format="%.4f", lineterminator="\n")
    pd.DataFrame(wide, index=K.index).astype(int).to_csv(out / "pair_correctness.csv", lineterminator="\n")
    print(d[d.language == "language_mean"].drop(columns=["language", "pairs"]).round(1).fillna("").to_string(index=False)); print("TRANSCRIPT_FOREST_OK")
