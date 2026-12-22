#!/usr/bin/env python3
"""Second computation of the forest results without importing the first: groups, folds, 45 fits, pair scores, point values by a
running sum in exact fractions, and intervals by an explicit loop over replicates.  Only the number parser is shared: the target is
read with the default parser of pandas, because the last binary digit of a target can change a tied split (see ../README.md).
Usage: python3 -B code/check.py"""
import csv, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
csv.field_size_limit(10 ** 9); RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; A = RUN / "analysis"; LANGS = ["java", "python", "cuda"]
SHORT = {"Qwen2.5-VL-7B": "qwen", "Qwen3-VL-8B": "qwen3", "Gemma-3-12B": "gemma", "Gemma4-12B": "gemma4", "InternVL3.5-8B": "internvl3_5"}


def table(path):
    with open(path, newline="", encoding="utf-8") as f: return list(csv.DictReader(f))


def one_fit(a):
    X, y, Z = a; return RandomForestRegressor(300, min_samples_leaf=2, random_state=42).fit(X, y).predict(Z)


def take(items, amount):
    """items: (weight, right) in ranking order"""
    left, hit = amount, 0
    for w, r in items:
        use = min(w, left); hit += use * r; left -= use
        if left <= 0: break
    return hit / amount


def interval_job(a):
    """replicates of (judge - forest) in one language at the coverages of `qs`"""
    gi, gj, F, J, qs, reps, seed = a; names = sorted(set(gi) | set(gj)); at = {g: k for k, g in enumerate(names)}; i = np.array([at[g] for g in gi]); j = np.array([at[g] for g in gj]); rng = np.random.default_rng(seed)
    C = rng.multinomial(len(names), [1 / len(names)] * len(names), size=reps); out = {k: np.empty((reps, len(qs))) for k in J}

    def acc(order, right, w, total):
        w = w[order]; r = right[order]; res = []
        for q in qs:
            t = q * total; k = int(np.argmax(np.cumsum(w) >= t - 1e-9)); s = w[:k].sum(); res.append((np.dot(w[:k], r[:k]) + (t - s) * r[k]) / t)
        return np.array(res)
    for b in range(reps):
        w = (C[b][i] * C[b][j]).astype(float); T = w.sum(); f = acc(*F, w, T)
        for k in J: out[k][b] = acc(*J[k], w, T) - f
    return out


def main():
    S = {r["rq0_id"]: r for r in table(EXP / "labels_dorn_corrected/snippets_552_with_human_ratings.csv")}; pairs = table(EXP / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv")
    Y = pd.read_csv(EXP / "labels_dorn_corrected/snippets_552_with_human_ratings.csv").set_index("rq0_id").human_score_z_within_dataset.to_dict(); assert all(abs(Y[i] - float(r["human_score_z_within_dataset"])) < 1e-15 for i, r in S.items())
    X = {}
    for path, ident in (("java/features_313.csv", "rq0_id"), ("python_cuda/source_features_27.csv", "snippet_uid")):
        for r in table(EXP / "original_archive/data/features_and_baseline_predictions" / path): X[r[ident]] = [float(v) for k, v in r.items() if k.startswith("feature_")]
    text = {i: " ".join(r["raw_code"].split()) for i, r in S.items()}; fold = {}
    for l in LANGS:
        order = sorted({text[i] for i in S if S[i]["language"] == l}); mix = np.random.default_rng(42).permutation(len(order)); f = {order[g]: n % 5 for n, g in enumerate(mix)}
        fold.update({i: f[text[i]] for i in S if S[i]["language"] == l})
    stored = {r["rq0_id"]: int(r["fold"]) for r in table(A / "folds.csv")}; assert stored == fold; print("folds equal:", len(fold))
    jobs = {}
    for l in LANGS:
        ids = sorted(i for i in S if S[i]["language"] == l)
        for a in range(5):
            for b in range(a, 5):
                tr = [i for i in ids if fold[i] != a and fold[i] != b]; te = [i for i in ids if fold[i] in (a, b)]; assert not {text[i] for i in tr} & {text[i] for i in te}
                jobs[l, a, b] = (tr, te)
    with ProcessPoolExecutor(int(os.environ.get("NP", 8))) as ex:
        res = list(ex.map(one_fit, [(np.array([X[i] for i in tr]), np.array([Y[i] for i in tr]), np.array([X[i] for i in te])) for tr, te in jobs.values()]))
        fit = {k: dict(zip(v[1], r)) for (k, v), r in zip(jobs.items(), res)}; P = {r["protocol_pair_id"]: r for r in table(A / "pair_predictions.csv")}; worst = 0.0; rows = {l: [] for l in LANGS}; assert len(P) == len(pairs) == 8809
        for r in pairs:
            i, j = r["snippet_i"], r["snippet_j"]; k = (r["language"], *sorted((fold[i], fold[j]))); a, b = fit[k][i], fit[k][j]; q = P[r["protocol_pair_id"]]
            zi, zj = (float(S[x]["human_score_z_within_dataset"]) for x in (i, j)); assert r["human_preference"] == (i if zi > zj else j) and abs(zi - zj) >= 0.2 - 1e-12
            worst = max(worst, abs(a - float(q["forest_score_i"])), abs(b - float(q["forest_score_j"]))); right = int((a > b) == (zi > zj) and a != b); assert right == int(q["forest_correct"]) and int(q["training_snippets"]) == len(jobs[k][0])
            rows[r["language"]].append(dict(id=r["protocol_pair_id"], conf=abs(a - b), right=right, i_better=zi > zj, gi=text[i], gj=text[j], same=S[i]["dataset_name"] == S[j]["dataset_name"]))
        print("pair scores: largest difference", worst); assert worst < 1e-9
        judge = {k: {} for k in SHORT.values()}
        for n in ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv"):
            for r in table(EXP / "original_archive/results/rq1_viability/pair_level" / n):
                if r["model_key"] in judge:
                    c = r.get("content_margin") or r.get("content_margin_c") or ""; judge[r["model_key"]][r["pair_id"]] = (float(c) if c not in ("", "nan") else None, r["valid"] in ("True", "1", "true", "1.0"))

        def series(l, k, keep=lambda r: True):
            rr = [r for r in sorted(rows[l], key=lambda r: r["id"]) if keep(r)]
            if k == "forest": return rr, sorted(range(len(rr)), key=lambda n: (-rr[n]["conf"], rr[n]["id"])), [r["right"] for r in rr], None
            c = [judge[k][r["id"]] for r in rr]; right = [int(x is not None and x != 0 and (x > 0) == r["i_better"]) for (x, _), r in zip(c, rr)]
            return rr, sorted(range(len(rr)), key=lambda n: (c[n][0] is None, -abs(c[n][0] or 0), rr[n]["id"])), right, sum(v for _, v in c)
        bad = 0; point = {}
        for r in table(A / "accuracy_at_coverage.csv"):
            k = "forest" if r["system"] == "Source forest" else SHORT[r["system"]]; q = Fraction(int(r["coverage_pct"]), 100); v = []
            for l in LANGS if r["language"] == "mean" else [r["language"]]:
                if (k, l, q) not in point: rr, o, y, _ = series(l, k); point[k, l, q] = take([(1, y[n]) for n in o], q * len(rr))
                v.append(point[k, l, q])
            d = abs(float(sum(v) / len(v)) * 100 - float(r["accuracy_pct"])); bad = max(bad, d)
        print("accuracy at coverage: largest difference", bad); assert bad < 1e-9
        for r in table(A / "judge_minus_forest.csv"):
            q = Fraction(int(r["coverage_pct"]), 100); ls = LANGS if r["language"] == "mean" else [r["language"]]; v = sum(point[SHORT[r["judge"]], l, q] - point["forest", l, q] for l in ls) / len(ls); bad = max(bad, abs(float(v) * 100 - float(r["difference_pp"])))
        for r in table(A / "accuracy_at_judge_decisions.csv"):
            k = SHORT[r["judge"]]; v, w, n = [], [], 0
            for l in LANGS:
                _, o, y, m = series(l, k); rr, of, yf, _ = series(l, "forest"); n += m; v.append(take([(1, yf[a]) for a in of], m)); w.append(take([(1, y[a]) for a in o], m)); assert m == int(r[l + "_decided"])
            assert n == int(r["decided"]); bad = max(bad, abs(100 * sum(v) / 3 - float(r["forest_accuracy_pct"])), abs(100 * sum(w) / 3 - float(r["largest_margins_accuracy_pct"])))
        inside = lambda r: r["same"] or not r["id"] or l_now != "java"
        for r in table(A / "within_dataset_half_coverage.csv"):
            v = []
            for l_now in LANGS:
                rr, o, y, _ = series(l_now, SHORT[r["judge"]], inside); _, of, yf, _ = series(l_now, "forest", inside); v.append(take([(1, y[a]) for a in o], Fraction(len(rr), 2)) - take([(1, yf[a]) for a in of], Fraction(len(rr), 2)))
            bad = max(bad, abs(float(sum(v) / 3) * 100 - float(r["difference_pp"])))
        print("differences, judge decisions, within-dataset pairs: largest difference", bad); assert bad < 1e-9
        todo = []
        for l_now in LANGS:
            for qs, reps, seed, keep in (([.25, .5, .75, 1.], 2000, 20261216, lambda r: True), ([.5], 10000, 20261220, inside)):
                rr, o, y, _ = series(l_now, "forest", keep); J = {k: (np.array(z[1]), np.array(z[2], float)) for k in SHORT.values() for z in [series(l_now, k, keep)]}
                todo.append(([l_now + "\0" + r["gi"] for r in rr], [l_now + "\0" + r["gj"] for r in rr], (np.array(o), np.array(y, float)), J, qs, reps, seed))
        B = list(ex.map(interval_job, todo))
    bad = 0
    for r in table(A / "judge_minus_forest.csv"):
        c = [25, 50, 75, 100].index(int(r["coverage_pct"])); k = SHORT[r["judge"]]; v = np.mean([B[2 * n][k][:, c] for n, l in enumerate(LANGS) if r["language"] in ("mean", l)], axis=0); lo, hi = np.percentile(100 * v, [2.5, 97.5]); bad = max(bad, abs(lo - float(r["ci_low"])), abs(hi - float(r["ci_high"])))
    for r in table(A / "within_dataset_half_coverage.csv"):
        v = np.mean([B[2 * n + 1][SHORT[r["judge"]]][:, 0] for n in range(3)], axis=0); lo, hi = np.percentile(100 * v, [2.5, 97.5]); bad = max(bad, abs(lo - float(r["ci_low"])), abs(hi - float(r["ci_high"])))
    print("interval ends: largest difference", bad); assert bad < 1e-6; print("FOREST_CHECK_OK")


if __name__ == "__main__": main()
