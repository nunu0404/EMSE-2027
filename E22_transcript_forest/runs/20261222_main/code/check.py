#!/usr/bin/env python3
"""Checks of transcript_forest.py.
(a) The earlier E3 forest is fitted again and scores the same transcripts through the same feature code: its stored snippet scores must come out.
(b) The final forest is scored a second time: one pair at a time, with the predictions of the 300 trees averaged here.
Usage: python3 -B code/check.py     -> analysis/earlier_and_final.csv"""
import contextlib, importlib.util, io, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("transcript_forest", RUN / "code/transcript_forest.py"); V = importlib.util.module_from_spec(s); s.loader.exec_module(V)
EXP, E3, F = V.EXP, V.E3, V.F
with contextlib.redirect_stdout(io.StringIO()): O = V.module("earlier_forest", E3 / "20261216_main/code/dornfix/e3_forest.py")
O.JAVA_TARGET = EXP / "labels_dorn_corrected/snippets_552_with_human_ratings.csv"
K = V.pairs883(); need = sorted(set(K.snippet_i) | set(K.snippet_j)); earlier = []
with contextlib.redirect_stdout(io.StringIO()): sets = O.training_sets()
for t in sets: earlier.append((O.forest().set_params(model__n_jobs=1).fit(t["train"][t["cols"]], t["train"][O.TARGET].astype(float)), t["cols"], set(t["test_ids"])))
s = F.snippets(); x = F.features(s.index); fold = F.folds(s).set_index("rq0_id").fold; y = s[F.TARGET].astype(float); cols = list(x.columns); fits = {}


def trees(lang, a, b):
    k = (lang, *sorted((fold[a], fold[b])))
    if k not in fits: fits[k] = V.fit(([i for i in s.index if s.language[i] == lang and fold[i] not in k[1:]], x, y)).estimators_
    return k, fits[k]


def mean(v): return 100 * np.mean([np.mean(np.array(v, float)[(K.language == l).to_numpy()]) for l in V.LANGS])


wide = pd.read_csv(RUN / "analysis/pair_correctness.csv", index_col=0); bad = 0; rows = []
for route, judge, run in V.ROUTES:
    T = V.transcripts(run, route)[1]; ids = [i for i in need if T[i] is not None]; at = {i: k for k, i in enumerate(ids)}; M = np.array([V.extract(T[i], cols) for i in ids])
    a = {}
    for m, c, test in earlier:
        g = [i for i in ids if i in test]
        if g: a.update(zip(g, m.predict(pd.DataFrame(M[[at[i] for i in g]], columns=c))))
    ref = pd.concat([pd.read_csv(E3 / run / f"{d}/snippet_predictions.csv") for d in ("forest_dornfix", "forest_plus_dornfix")]); ref = ref[(ref.repeat == 1) & (ref.route == route) & (ref.variant == "archived_call")].set_index("snippet").predicted_score; assert ref.index.is_unique
    dev = max(abs(a[i] - ref[i]) for i in ids); old, new, memo = [], [], {}
    for q in K.itertuples():
        i, j = q.snippet_i, q.snippet_j
        if T[i] is None or T[j] is None: old.append(False); new.append(False); continue
        old.append(a[i] != a[j] and (i if a[i] > a[j] else j) == q.gold); k, est = trees(q.language, i, j)
        if k not in memo: memo[k] = np.mean([t.predict(M.astype(np.float32)) for t in est], axis=0)
        u, v = memo[k][at[i]], memo[k][at[j]]; new.append(abs(u - v) > 1e-12 and (i if u > v else j) == q.gold)
    d = int((np.array(new, int) != wide[f"{route}|{judge}|archived_call"].reindex(K.index).to_numpy()).sum()); bad += d + (dev > 1e-9)
    rows.append(dict(route=route, judge=judge, earlier_e3_forest=mean(old), final_forest=mean(new))); print(route, judge, f"| earlier forest {mean(old):.2f}, stored scores reproduced: {dev < 1e-9} | final forest {mean(new):.2f}, pairs that differ from transcript_forest.py: {d}", flush=True)
pd.DataFrame(rows).to_csv(RUN / "analysis/earlier_and_final.csv", index=False, float_format="%.4f", lineterminator="\n"); print("TRANSCRIPT_FOREST_CHECK_OK" if not bad else "TRANSCRIPT_FOREST_CHECK_FAIL"); sys.exit(bool(bad))
