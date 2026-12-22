"""Independent recount for C3 (Scalabrino pool). Does not import the E14 code or c3_split_half_ties.py.
Ratings are integers, so a half is summarised by the integer sum of its 4 ratings per snippet; a tie is exact equality
of two sums. Recounts (a) all 315 distinct splits, (b) the 1,000 seed-42 splits of the E14 stream (the generator is
advanced past the three earlier pools: 4,965, 4,961 and 121 matrix rows x 1,000 permutations)."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import io
import itertools
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT + "")
R = EXP / "E15_supplement/runs/20261221_main"
OUT = R / "analysis/C3_split_half"
with zipfile.ZipFile(EXP / "benchmarks/downloads/Dataset.zip") as z:  # downloaded by benchmarks/fetch_benchmarks.sh
    scores = list(csv.reader(io.TextIOWrapper(z.open("Dataset/scores.csv"), encoding="utf-8", newline="")))
M = np.array([[int(v) for v in row[1:]] for row in scores[1:]])
assert M.shape == (9, 200), M.shape
snip = {}
for r in csv.DictReader(open(EXP / "original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv")):
    if r["dataset_name"] == "Scalabrino":
        snip[r["rq0_id"]] = int(r["snippet_id"]) - 1
pairs = [r for r in csv.DictReader(open(EXP / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv"))
         if r["language"] == "java" and r["dataset_name_i"] == "Scalabrino" and r["dataset_name_j"] == "Scalabrino"]
java = [r for r in csv.DictReader(open(EXP / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv")) if r["language"] == "java"]
ncross = sum(r["dataset_name_i"] != r["dataset_name_j"] for r in java)
I = np.array([snip[r["snippet_i"]] for r in pairs]); J = np.array([snip[r["snippet_j"]] for r in pairs])
diff = np.array([r["difficulty"] for r in pairs])
print("Scalabrino pairs", len(pairs), "java cross-study pairs", ncross)


def count(splits):
    res = {}
    for b in ("easy", "medium", "hard", "pooled"):
        m = np.ones(len(I), bool) if b == "pooled" else diff == b
        bt = ot = ag = dis = 0
        for f, s in splits:
            s1 = M[list(f)].sum(0); s2 = M[list(s)].sum(0)
            d1 = np.sign(s1[I] - s1[J])[m]; d2 = np.sign(s2[I] - s2[J])[m]
            bt += int(((d1 == 0) & (d2 == 0)).sum()); ot += int(((d1 == 0) ^ (d2 == 0)).sum())
            ag += int(((d1 != 0) & (d1 == d2)).sum()); dis += int(((d1 * d2) == -1).sum())
        tot = int(m.sum()) * len(splits)
        assert bt + ot + ag + dis == tot
        res[b] = dict(n_pairs=int(m.sum()), cells=tot, both_tied=bt, one_tied=ot, untied_agree=ag, untied_disagree=dis,
                      existing=100 * (ag + 0.5 * bt) / tot, untied_pooled=100 * ag / (ag + dis))
    return res


ex = []
for out in range(9):
    rest = [r for r in range(9) if r != out]
    for f in itertools.combinations(rest, 4):
        if rest[0] in f:
            ex.append((f, tuple(r for r in rest if r not in f)))
assert len(ex) == 315
rng = np.random.default_rng(42)
for n in (4965, 4961, 121):
    for _ in range(1000):
        rng.permutation(n)
rd = []
for _ in range(1000):
    p = rng.permutation(9)
    rd.append((tuple(p[:4]), tuple(p[4:8])))
import pandas as pd  # noqa: E402
ok = True
rows = []
for name, sp, f, sel in (("exhaustive315", ex, "c3_scalabrino_exhaustive_splits.csv", None),
                         ("seed42_1000", rd, "c3_tie_rule_comparison.csv", "Scalabrino")):
    res = count(sp)
    T = pd.read_csv(OUT / f)
    T = T[T.benchmark_pool == "Scalabrino"].set_index("difficulty")
    for b, r in res.items():
        t = T.loc[b]
        same = (r["both_tied"] == t.cells_both_tied and r["one_tied"] == t.cells_one_tied
                and r["untied_agree"] == t.cells_untied_agree and r["untied_agree"] + r["untied_disagree"] == t.cells_untied
                and abs(r["existing"] - t.existing_rule_pct) < 1e-9
                and abs(r["untied_pooled"] - t.untied_both_agreement_pct_pooled_over_splits) < 1e-9)
        ok &= bool(same)
        rows.append(dict(splits=name, difficulty=b, **r, matches_main_table=bool(same)))
        print(name, b, r, "match" if same else "MISMATCH")
pd.DataFrame(rows).to_csv(OUT / "c3_recount_scalabrino.csv", index=False)
print("C3_RECOUNT_DONE all_match=%s" % ok)
