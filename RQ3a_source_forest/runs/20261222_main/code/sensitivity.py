#!/usr/bin/env python3
"""Sensitivity of the source forest: fold seeds 43-47 (S1), forest seeds 43-47 (S2), training rows in feature-file order (S3),
another scikit-learn version (S4), exact decimal conversion of the input numbers (S5) and other bootstrap draws for the main
forest (S6).  S5 and S6 were added after the main run.  These results stand next to the main values and
never replace them.
Usage: python3 -B code/sensitivity.py S1|S2|S3|S5|S6     (pinned versions)
       python3 -B code/sensitivity.py S4           (run it in an environment with scikit-learn 1.8.0)
Each call writes analysis/sensitivity/<part>_<table>.csv"""
import sys
from pathlib import Path
import pandas as pd, sklearn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import forest as F, analyze as A


def variants(part, s):
    if part == "S1": return {f"fold seed {k}": dict(fold=k) for k in range(43, 48)}
    if part == "S2": return {f"forest seed {k}": dict(forest_seed=k) for k in range(43, 48)}
    if part == "S4": return {f"scikit-learn {sklearn.__version__}": {}}
    if part == "S5": return {"exact decimal conversion": dict(parser="round_trip")}
    if part == "S6": return {f"bootstrap seed {k}, {n} draws": dict(boot=(n, k)) for n, k in [(2000, 20261216 + d) for d in range(1, 6)] + [(10000, 20261216)]}
    a = pd.read_csv(F.FEAT / "java/features_313.csv").rq0_id; b = pd.read_csv(F.FEAT / "python_cuda/source_features_27.csv").snippet_uid
    return {"training rows in feature-file order": dict(row_order=[i for i in [*a, *b] if i in s.index])}


if __name__ == "__main__":
    part = sys.argv[1]; assert part in ("S1", "S2", "S3", "S4", "S5", "S6"); assert (sklearn.__version__ == "1.8.0") == (part == "S4"), sklearn.__version__
    s = F.snippets(); pairs = F.pair_table(); T = {}
    for name, v in variants(part, s).items():
        v = dict(v); parser = v.pop("parser", None); boot = v.pop("boot", (2000, 20261216))
        p = F.predict(F.snippets(parser), F.features(s.index, parser), pairs, F.folds(s, v.pop("fold", 42)), **v)
        for n, d in A.evaluate(p, *boot).items(): d.insert(0, "variant", name); d.insert(0, "part", part); T.setdefault(n, []).append(d)
    out = F.RUN / "analysis/sensitivity"; out.mkdir(parents=True, exist_ok=True); T = {n: pd.concat(d) for n, d in T.items()}
    for n, d in T.items(): d.to_csv(out / f"{part}_{n}.csv", index=False)
    a = T["accuracy_at_coverage"]; a = a[a.system.eq("Source forest")]; print(a.pivot(index=["variant", "language"], columns="coverage_pct", values="accuracy_pct").round(2).to_string())
    d = T["judge_minus_forest"]; d = d[d.language.eq("mean")]; print(d.round(2).to_string(index=False)); print(part, "SENSITIVITY_OK")
