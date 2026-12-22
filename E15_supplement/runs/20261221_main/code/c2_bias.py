#!/usr/bin/env python3
"""C2 (protocol section 2): out-of-fold mean-bias removal. CPU only, reads the E1 paired.csv; no human label enters b-hat.

m1 = margin of the AB call (snippet_i shown first, label A), m2 = margin of the BA call (snippet_j first, label A);
margin = logit(A) - logit(B). b = (m1 + m2)/2, c = (m1 - m2)/2.
Rules:  a  stored last-verdict parser verdicts (accepted = both orders parse and name one snippet)
        b  sign rule on the raw margins (m1 > 0 and m2 < 0 -> snippet_i; m1 < 0 and m2 > 0 -> snippet_j; else deferred)
        c  the same sign rule after subtracting the out-of-fold b-hat from both margins
        d  score average: sign of c (0 or missing = wrong)
Outputs (analysis/C2_mean_bias/): folds.csv, bhat.csv, rules.csv, contrasts.csv, overlap.csv, pair_level.csv, checks.txt
"""
import csv
import os
import sys
from collections import defaultdict
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("C12_TEST_OUT", RUN / "analysis/C2_mean_bias"))  # test override only
OUT.mkdir(parents=True, exist_ok=True)
LANGS = ["java", "python", "cuda"]
JUDGES = ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]
ARMS = ["text", "image_rerun", "image_archive"]
B, SEED, K, CH = int(os.environ.get('C12_TEST_B', 10000)), 20261221, 5, 1000
RULES = ["a", "b", "c", "d"]


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


rows = defaultdict(dict)
for r in csv.DictReader(open(RUN.parents[2] / "E1_text_vs_image/results_dornfix/paired.csv")):
    if r["scope"] == "full":
        rows[r["model_key"]][r["protocol_pair_id"]] = r
assert sorted(rows) == sorted(JUDGES) and all(len(v) == 8809 for v in rows.values())
ref = rows["qwen"]
ids = {l: sorted(k for k, r in ref.items() if r["language"] == l) for l in LANGS}
for j in JUDGES:
    assert all((rows[j][k]["snippet_i"], rows[j][k]["snippet_j"], rows[j][k]["cluster_i"], rows[j][k]["human_preference"]) ==
               (ref[k]["snippet_i"], ref[k]["snippet_j"], ref[k]["cluster_i"], ref[k]["human_preference"]) for k in ref)

# ---------------------------------------------------------------- folds of normalised-source groups, bootstrap weights
# cluster_i / cluster_j are the whitespace-normalised source groups (verified in c1_recount.py -> cluster_check.txt)
rng_f = np.random.default_rng(SEED)
rng_b = np.random.default_rng(SEED)
D = {}
fold_rows = []
COMBOS = list(combinations_with_replacement(range(K), 2))  # 15 unordered fold pairs
for l in LANGS:
    ci = np.array([int(ref[k]["cluster_i"]) for k in ids[l]])
    cj = np.array([int(ref[k]["cluster_j"]) for k in ids[l]])
    u, inv = np.unique(np.concatenate([ci, cj]), return_inverse=True)
    gi, gj = inv[:len(ci)], inv[len(ci):]
    assert not (gi == gj).any()
    perm = rng_f.permutation(len(u))
    fold = np.empty(len(u), dtype=int)
    fold[perm] = np.arange(len(u)) % K
    fold_rows += [dict(language=l, cluster=int(c), fold=int(f)) for c, f in zip(u, fold)]
    fi, fj = fold[gi], fold[gj]
    lo_, hi_ = np.minimum(fi, fj), np.maximum(fi, fj)
    combo = np.array([COMBOS.index((a, b)) for a, b in zip(lo_, hi_)])
    # training mask per combo: neither snippet group of the training pair lies in the folds of the evaluation pair
    train = np.stack([~np.isin(fi, cb) & ~np.isin(fj, cb) for cb in COMBOS]).astype(np.float64)  # (15, n)
    cnt = rng_b.multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(np.float32)
    D[l] = dict(fi=fi, fj=fj, combo=combo, train=train, W=cnt[:, gi] * cnt[:, gj],
                hp_i=np.array([ref[k]["human_preference"] == ref[k]["snippet_i"] for k in ids[l]]))
    assert all(ref[k]["human_preference"] in (ref[k]["snippet_i"], ref[k]["snippet_j"]) for k in ids[l])
with open(OUT / "folds.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["language", "cluster", "fold"])
    w.writeheader()
    w.writerows(fold_rows)


def ci95(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(lo), float(hi)


def sign_rule(m1, m2, hp_i):
    """-> accepted, chose snippet_i, correct (arrays broadcast over leading axes); NaN or 0 -> deferred"""
    ch_i = (m1 > 0) & (m2 < 0)
    ch_j = (m1 < 0) & (m2 > 0)
    return ch_i | ch_j, ch_i, (ch_i & hp_i) | (ch_j & ~hp_i)


def bhat_of(w, bvals, bfin, train):
    """w (R, n) weights; -> (R, 15) weighted mean of b over the training pairs with finite margins"""
    num = w @ (train * (bvals * bfin)).T
    den = w @ (train * bfin).T
    return num / den


def topk(w_sorted, v_sorted, starts, target):
    """score-average accuracy among the `target` (weighted) pairs with the largest |c|; a tie group at the cut enters
    with a fractional weight"""
    Wg = np.add.reduceat(w_sorted, starts, axis=1)
    Cg = np.add.reduceat(w_sorted * v_sorted, starts, axis=1)
    cum = np.cumsum(Wg, axis=1)
    take = np.clip(target[:, None] - (cum - Wg), 0, Wg)
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(Wg > 0, take * Cg / Wg, 0.0)
        return part.sum(axis=1) / target


res = {}       # (judge, arm, lang) -> {name: (point, boot array)}
bhat_rows, overlap_rows, pair_rows, checks = [], [], [], []
max_inv = 0.0
for j in JUDGES:
    for arm in ARMS:
        for l in LANGS:
            d = D[l]
            R = [rows[j][k] for k in ids[l]]
            n = len(R)
            m1 = np.array([fnum(r[f"{arm}_margin_AB"]) for r in R])
            m2 = np.array([fnum(r[f"{arm}_margin_BA"]) for r in R])
            hp_i = d["hp_i"]
            fin = np.isfinite(m1) & np.isfinite(m2)
            bfin = fin.astype(np.float64)
            bvals = np.where(fin, (m1 + m2) / 2, 0.0)
            c = (m1 - m2) / 2
            # stored columns agree with the definitions used here
            c_st = np.array([fnum(r[f"{arm}_content_margin_c"]) for r in R])
            b_st = np.array([fnum(r[f"{arm}_position_margin_b"]) for r in R])
            assert np.array_equal(np.isfinite(c_st), fin) and np.allclose(c_st[fin], c[fin]) and np.allclose(b_st[fin], bvals[fin])
            # rule a (stored)
            a_acc = np.array([r[f"{arm}_accepted"] == "True" for r in R])
            a_i = np.array([r[f"{arm}_strict_choice"] == r["snippet_i"] for r in R]) & a_acc
            a_cor = np.array([r[f"{arm}_accepted_correct"] == "True" for r in R])
            assert np.array_equal(a_cor, a_acc & (a_i == hp_i))
            a_pf = np.array([r[f"{arm}_parse_failure_pair"] == "True" for r in R])
            a_AA = np.array([r[f"{arm}_AA"] == "True" for r in R])
            a_BB = np.array([r[f"{arm}_BB"] == "True" for r in R])
            assert not (a_acc & (a_pf | a_AA | a_BB)).any() and (a_acc | a_pf | a_AA | a_BB).all()
            # rule b, d
            b_acc, b_i, b_cor = sign_rule(m1, m2, hp_i)
            d_dec = fin & (c != 0)
            d_i = d_dec & (c > 0)
            d_cor = d_dec & ((c > 0) == hp_i)
            assert np.array_equal(d_cor, np.array([r[f"{arm}_avg_correct"] == "True" for r in R]))
            # rule c, point estimate
            bh0 = bhat_of(np.ones((1, n)), bvals, bfin, d["train"])[0]          # (15,)
            bh_pair = bh0[d["combo"]]
            c_acc, c_i, c_cor = sign_rule(m1 - bh_pair, m2 - bh_pair, hp_i)
            inv_diff = np.nanmax(np.abs(((m1 - bh_pair) - (m2 - bh_pair)) / 2 - c)) if fin.any() else 0.0
            max_inv = max(max_inv, float(inv_diff))
            # tie groups of |c| for the equal-volume comparison
            key = np.where(fin, -np.abs(c), np.inf)
            order = np.argsort(key, kind="stable")
            ks = key[order]
            starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
            v_sorted = d_cor[order].astype(np.float64)

            def point(acc, cor):
                w1 = np.ones((1, n))
                vol = np.array([acc.sum()], dtype=np.float64)
                return dict(cov=acc.mean(), E=cor.mean(), cond=cor.sum() / acc.sum(),
                            eqv=topk(w1[:, order], v_sorted, starts, vol)[0])

            P = {"a": point(a_acc, a_cor), "b": point(b_acc, b_cor), "c": point(c_acc, c_cor), "d": point(d_dec, d_cor)}
            BS = {r: {m: np.empty(B) for m in ("cov", "E", "cond", "eqv")} for r in RULES}
            bh_all = np.empty(B)
            bh_c_minmax = np.empty((B, 2))
            fixed = {"a": (a_acc, a_cor), "b": (b_acc, b_cor), "d": (d_dec, d_cor)}
            for s in range(0, B, CH):
                w = d["W"][s:s + CH].astype(np.float64)
                tot = w.sum(axis=1)
                ws = w[:, order]
                bh = bhat_of(w, bvals, bfin, d["train"])                         # (CH, 15), recomputed in every draw
                bh_c_minmax[s:s + CH] = np.c_[bh.min(axis=1), bh.max(axis=1)]
                bh_all[s:s + CH] = (w @ bvals) / (w @ bfin)
                bp = bh[:, d["combo"]]                                           # (CH, n)
                acc, _, cor = sign_rule(m1[None] - bp, m2[None] - bp, hp_i[None])
                vols = {"c": ((w * acc).sum(axis=1), (w * cor).sum(axis=1))}
                for r_, (ac_, co_) in fixed.items():
                    vols[r_] = (w @ ac_.astype(np.float64), w @ co_.astype(np.float64))
                for r_, (va, vc) in vols.items():
                    BS[r_]["cov"][s:s + CH] = va / tot
                    BS[r_]["E"][s:s + CH] = vc / tot
                    with np.errstate(divide="ignore", invalid="ignore"):
                        BS[r_]["cond"][s:s + CH] = vc / va
                    BS[r_]["eqv"][s:s + CH] = topk(ws, v_sorted, starts, va)
            res[(j, arm, l)] = (P, BS)
            lo, hi = ci95(bh_all)
            bhat_rows.append(dict(judge=j, arm=arm, language=l, n_pairs=n, n_finite_both_margins=int(fin.sum()),
                                  mean_b_all_pairs=round(float(bvals[fin].mean()), 6), lo=round(lo, 6), hi=round(hi, 6),
                                  sd_b=round(float(bvals[fin].std(ddof=1)), 6), bhat_fold_min=round(float(bh0.min()), 6),
                                  bhat_fold_max=round(float(bh0.max()), 6),
                                  min_training_pairs=int((d["train"] * bfin).sum(axis=1).min()),
                                  max_training_pairs=int((d["train"] * bfin).sum(axis=1).max()),
                                  share_m1_positive_pct=round(100 * float((m1[fin] > 0).mean()), 4),
                                  share_m2_positive_pct=round(100 * float((m2[fin] > 0).mean()), 4)))
            # deferral breakdown and overlaps (pair counts)
            for name, (x_acc, x_i, y_acc, y_i) in {"a_vs_b": (a_acc, a_i, b_acc, b_i), "a_vs_c": (a_acc, a_i, c_acc, c_i),
                                                    "b_vs_c": (b_acc, b_i, c_acc, c_i)}.items():
                both = x_acc & y_acc
                overlap_rows.append(dict(judge=j, arm=arm, language=l, rules=name, n=n, both_accept=int(both.sum()),
                                         first_only=int((x_acc & ~y_acc).sum()), second_only=int((~x_acc & y_acc).sum()),
                                         neither=int((~x_acc & ~y_acc).sum()),
                                         same_choice_in_both=int((both & (x_i == y_i)).sum()),
                                         first_only_correct=int((x_acc & ~y_acc & (x_i == hp_i)).sum()),
                                         second_only_correct=int((~x_acc & y_acc & (y_i == hp_i)).sum())))
            m1c, m2c = m1 - bh_pair, m2 - bh_pair
            defer = {
                "a": dict(parse_failure=int(a_pf.sum()), both_first_label=int(a_AA.sum()), both_second_label=int(a_BB.sum()), zero_margin=0),
                "b": dict(parse_failure=int((~fin).sum()), both_first_label=int((fin & (m1 > 0) & (m2 > 0)).sum()),
                          both_second_label=int((fin & (m1 < 0) & (m2 < 0)).sum()),
                          zero_margin=int((fin & ((m1 == 0) | (m2 == 0))).sum())),
                "c": dict(parse_failure=int((~fin).sum()), both_first_label=int((fin & (m1c > 0) & (m2c > 0)).sum()),
                          both_second_label=int((fin & (m1c < 0) & (m2c < 0)).sum()),
                          zero_margin=int((fin & ((m1c == 0) | (m2c == 0))).sum())),
                "d": dict(parse_failure=int((~fin).sum()), both_first_label=0, both_second_label=0, zero_margin=int((fin & (c == 0)).sum())),
            }
            res[(j, arm, l)] += (defer, dict(a=(a_acc, a_cor), b=(b_acc, b_cor), c=(c_acc, c_cor), d=(d_dec, d_cor)),
                                 int((a_pf & fin).sum()), int((~a_pf & ~fin).sum()))
            for q, k in enumerate(ids[l]):
                pair_rows.append(dict(judge=j, arm=arm, language=l, protocol_pair_id=k, fold_i=int(d["fi"][q]), fold_j=int(d["fj"][q]),
                                      m1=m1[q], m2=m2[q], bhat=float(bh_pair[q]),
                                      a=("i" if a_i[q] else "j") if a_acc[q] else "", b=("i" if b_i[q] else "j") if b_acc[q] else "",
                                      c=("i" if c_i[q] else "j") if c_acc[q] else "", d=("i" if d_i[q] else "j") if d_dec[q] else "",
                                      human="i" if hp_i[q] else "j"))
        print("done", j, arm, flush=True)

checks.append(f"max |c after subtraction - c before| over all judges, arms, pairs: {max_inv:.3e} (invariant up to rounding)")
assert max_inv < 1e-9

# ---------------------------------------------------------------- tables
MEAS = [("cov", "coverage_pct"), ("cond", "conditional_accuracy_pct"), ("E", "overall_correct_pct"),
        ("eqv", "score_average_accuracy_at_same_volume_pct")]
rule_rows, con_rows = [], []
for j in JUDGES:
    for arm in ARMS:
        per = {l: res[(j, arm, l)] for l in LANGS}
        for scope in LANGS + ["language_mean", "pooled_pairs"]:
            for r_ in RULES:
                row = dict(judge=j, arm=arm, scope=scope, rule=r_)
                if scope == "pooled_pairs":
                    acc = np.concatenate([per[l][3][r_][0] for l in LANGS])
                    cor = np.concatenate([per[l][3][r_][1] for l in LANGS])
                    row.update(n=len(acc), accepted=int(acc.sum()), correct=int(cor.sum()),
                               coverage_pct=round(100 * acc.mean(), 4), conditional_accuracy_pct=round(100 * cor.sum() / acc.sum(), 4),
                               overall_correct_pct=round(100 * cor.mean(), 4))
                    for key in ("parse_failure", "both_first_label", "both_second_label", "zero_margin"):
                        row["deferred_" + key] = sum(per[l][2][r_][key] for l in LANGS)
                else:
                    ls = LANGS if scope == "language_mean" else [scope]
                    acc = np.concatenate([per[l][3][r_][0] for l in ls])
                    cor = np.concatenate([per[l][3][r_][1] for l in ls])
                    row.update(n=len(acc), accepted=int(acc.sum()), correct=int(cor.sum()))
                    for m, name in MEAS:
                        pt = np.mean([per[l][0][r_][m] for l in ls])
                        lo, hi = ci95(np.mean([per[l][1][r_][m] for l in ls], axis=0))
                        row.update({name: round(100 * pt, 4), name + "_lo": round(100 * lo, 4), name + "_hi": round(100 * hi, 4)})
                    for key in ("parse_failure", "both_first_label", "both_second_label", "zero_margin"):
                        row["deferred_" + key] = sum(per[l][2][r_][key] for l in ls)
                rule_rows.append(row)
        for scope in LANGS + ["language_mean"]:
            ls = LANGS if scope == "language_mean" else [scope]

            def val(r_, m):
                return (np.mean([per[l][0][r_][m] for l in ls]), np.mean([per[l][1][r_][m] for l in ls], axis=0))

            cons = [(f"{x}_minus_{y}", m, val(x, m), val(y, m)) for x, y in (("c", "a"), ("c", "b"), ("b", "a"), ("d", "c"), ("d", "a"))
                    for m in ("cov", "cond", "E")]
            cons += [(f"{x}_conditional_minus_score_average_at_same_volume", "cond_vs_eqv", val(x, "cond"), val(x, "eqv")) for x in "abc"]
            for name, m, (p1, b1), (p2, b2) in cons:
                lo, hi = ci95(b1 - b2)
                con_rows.append(dict(judge=j, arm=arm, scope=scope, contrast=name,
                                     measure=dict(MEAS).get(m, "conditional_accuracy_pct_vs_score_average_top_k"),
                                     diff_pp=round(100 * (p1 - p2), 4), lo=round(100 * lo, 4), hi=round(100 * hi, 4),
                                     reading="positive" if lo > 0 else "negative" if hi < 0 else "interval includes 0"))
        checks.append(f"{j} {arm}: pairs with a stored parse failure but both margins finite: "
                      f"{sum(per[l][4] for l in LANGS)}; pairs without stored parse failure but a missing margin: "
                      f"{sum(per[l][5] for l in LANGS)}")


def dump(name, rws):
    fields = []
    for r in rws:
        fields += [k for k in r if k not in fields]
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rws)


dump("rules.csv", rule_rows)
dump("contrasts.csv", con_rows)
dump("bhat.csv", bhat_rows)
dump("overlap.csv", overlap_rows)
dump("pair_level.csv", pair_rows)
checks.append(f"bootstrap: {B} snippet-cluster draws per language, seed {SEED}; b-hat recomputed inside every draw "
              f"(15 fold-pair values per language); folds fixed across draws")
(OUT / "checks.txt").write_text("\n".join(checks) + "\n")
print("\n".join(checks))
print("C2_BIAS_OK")
