#!/usr/bin/env python3
"""Source-feature forest with the setting fixed in ../README.md: folds, fits and one row per pair.  CPU only.
Usage: python3 -B code/forest.py            -> analysis/folds.csv, analysis/pair_predictions.csv, analysis/environment.json"""
import itertools, json, os, platform, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn
from sklearn.ensemble import RandomForestRegressor
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; LAB = EXP / "labels_dorn_corrected"
FEAT = EXP / "original_archive/data/features_and_baseline_predictions"
LANGS = ("java", "python", "cuda"); TARGET = "human_score_z_within_dataset"; PINNED = {"numpy": "2.5.0", "scikit-learn": "1.9.0", "pandas": "3.0.1"}


def snippets(parser=None):
    """parser None = the default number parser of pandas (main run); "round_trip" = exact decimal conversion (S5)"""
    s = pd.read_csv(LAB / "snippets_552_with_human_ratings.csv", float_precision=parser).set_index("rq0_id").sort_index()
    assert len(s) == 552 and s[TARGET].notna().all()
    return s


def features(ids, parser=None):
    a = pd.read_csv(FEAT / "java/features_313.csv", float_precision=parser).set_index("rq0_id")
    b = pd.read_csv(FEAT / "python_cuda/source_features_27.csv", float_precision=parser).rename(columns={"snippet_uid": "rq0_id"}).set_index("rq0_id")
    cols = [c for c in a.columns if c.startswith("feature_")]
    x = pd.concat([a[cols], b[cols]]).loc[ids]
    assert len(cols) == 27 and x.index.is_unique and x.notna().all().all()
    return x


def pair_table():
    p = pd.read_csv(LAB / "rq1_pairs_9000_seed42.csv").sort_values(["language", "protocol_pair_id"]).reset_index(drop=True)
    assert len(p) == 8809 and (p.human_preference.eq(p.snippet_i) | p.human_preference.eq(p.snippet_j)).all()
    return p


def folds(s, seed=42):
    """one row per snippet: its source group (number in sorted source order), position after the shuffle, fold"""
    out = []
    for lang in LANGS:
        d = s[s.language == lang]; key = d.raw_code.map(lambda c: re.sub(r"\s+", " ", c).strip())
        groups = sorted(key.unique()); order = np.random.default_rng(seed).permutation(len(groups))
        place = {groups[g]: k for k, g in enumerate(order)}; number = {g: k for k, g in enumerate(groups)}
        out += [dict(rq0_id=i, language=lang, source_group=number[key[i]], shuffled_position=place[key[i]], fold=place[key[i]] % 5) for i in d.index]
    return pd.DataFrame(out).sort_values("rq0_id").reset_index(drop=True)


def _fit(job):
    train, test, x, y, seed = job
    m = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=1)
    return dict(zip(test, m.fit(x.loc[train].to_numpy(), y.loc[train].to_numpy()).predict(x.loc[test].to_numpy())))


def predict(s, x, pairs, f, forest_seed=42, row_order=None, jobs=None):
    fold = f.set_index("rq0_id").fold; y = s[TARGET].astype(float); todo, names = [], []
    for lang in LANGS:
        ids = [i for i in (row_order if row_order is not None else s.index) if s.language[i] == lang]
        for u, v in itertools.combinations_with_replacement(range(5), 2):
            todo.append(([i for i in ids if fold[i] not in (u, v)], [i for i in ids if fold[i] in (u, v)], x, y, forest_seed)); names.append((lang, u, v))
    with ProcessPoolExecutor(jobs or int(os.environ.get("NP", os.cpu_count() and min(8, os.cpu_count())))) as ex:
        fitted = dict(zip(names, ex.map(_fit, todo)))
    size = {n: len(t[0]) for n, t in zip(names, todo)}; rows = []
    for r in pairs.itertuples():
        a, b = int(fold[r.snippet_i]), int(fold[r.snippet_j]); k = (r.language, min(a, b), max(a, b)); si, sj = fitted[k][r.snippet_i], fitted[k][r.snippet_j]
        pick = r.snippet_i if si > sj else r.snippet_j if sj > si else ""
        rows.append(dict(protocol_pair_id=r.protocol_pair_id, language=r.language, snippet_i=r.snippet_i, snippet_j=r.snippet_j, fold_i=a, fold_j=b, training_snippets=size[k],
                         forest_score_i=si, forest_score_j=sj, forest_choice=pick, human_preference=r.human_preference, forest_correct=int(pick == r.human_preference)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    have = {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__}
    if have != PINNED: print("WARNING versions differ from the fixed setting:", have, "expected", PINNED)
    s = snippets(); x = features(s.index); pairs = pair_table(); f = folds(s); p = predict(s, x, pairs, f)
    out = RUN / "analysis"; out.mkdir(exist_ok=True); f.to_csv(out / "folds.csv", index=False); p.to_csv(out / "pair_predictions.csv", index=False)
    env = dict(python=platform.python_version(), **have, scipy=scipy.__version__, machine=platform.machine(), system=platform.system(), features=list(x.columns))
    (out / "environment.json").write_text(json.dumps(env, indent=1) + "\n")
    print(f.groupby(["language", "fold"]).size().unstack().to_string()); print({l: round(100 * p[p.language == l].forest_correct.mean(), 4) for l in LANGS}, "ties", int(p.forest_choice.eq("").sum())); print("FOREST_FIT_OK")
