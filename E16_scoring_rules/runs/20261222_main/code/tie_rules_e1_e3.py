#!/usr/bin/env python3
"""E1 and E3 score-averaging quantities under four rules for undecided averages (exact zero = tie, no margin = missing).
A tie 0.5 / missing 0.5; B tie 0 / missing 0 (common rule); C tie 0.5 / missing 0; D pairs with a nonzero margin only.
Inputs: E1 results_dornfix/paired.csv (8,809 pairs), E3 analysis_plus_dornfix/pair_level.csv (883 pairs, 3 repeats, route means over repeats).
Intervals: 10,000 draws of snippet groups within language, seed 20261222, equal-weight language mean. Post hoc sensitivity, no new tests."""
import csv, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); sys.dont_write_bytecode = True
from recount import Boot, LANGS, EXP, RUN, table, LAB
PK = EXP; J = dict(qwen="Qwen2.5-VL-7B", qwen3="Qwen3-VL-8B", gemma="Gemma-3-12B", gemma4="Gemma4-12B", internvl3_5="InternVL3.5-8B"); out = []


def credit(ok, tie, mis):
    """rule -> (credit, weight)"""
    one = np.ones(len(ok)); return {"A": (ok + .5 * tie + .5 * mis, one), "B": (ok * 1., one), "C": (ok + .5 * tie, one), "D": (ok * 1., 1. - tie - mis)}


def lang_mean(V, S, ix, a, b):
    """equal-weight language mean of sum(row a)/sum(row b), point and draws"""
    return np.mean([V[a][i].sum() / V[b][i].sum() for i in ix]) * 100, np.mean([s[:, a] / s[:, b] for s in S], axis=0) * 100


def put(sec, model, qty, rule, v, d, ties="", mis="", note=""):
    lo, hi = np.percentile(d, [2.5, 97.5]); out.append(dict(section=sec, model=model, quantity=qty, rule=rule, value=v, ci_low=lo, ci_high=hi, ties=ties, missing=mis, zero_in_interval="" if "accuracy (%)" in qty else bool(lo <= 0 <= hi), note=note))


# ---- E1: text and image arms
P0 = [r for r in table(PK / "E1_text_vs_image/results_dornfix/paired.csv") if r["scope"] == "full"]
for mk, name in J.items():
    P = sorted([r for r in P0 if r["model_key"] == mk], key=lambda r: (LANGS.index(r["language"]), r["protocol_pair_id"])); assert len(P) == 8809; bt = Boot(P); V, at = [], {}; cnt = {}
    for arm in ("text", "image_rerun", "image_archive"):
        c = np.array([float(r[f"{arm}_content_margin_c"] or "nan") for r in P]); g = np.array([1 if r["human_preference"] == r["snippet_i"] else -1 for r in P]); mis = np.isnan(c); tie = c == 0; ok = np.sign(np.nan_to_num(c)) == g; cnt[arm] = (int(tie.sum()), int(mis.sum()))
        for ru, (x, w) in credit(ok, tie, mis).items(): at[arm, ru] = len(V); V += [x, w]
        acc = np.array([r[f"{arm}_accepted"] == "True" for r in P]); right = np.array([r[f"{arm}_strict_choice"] == r["human_preference"] for r in P]) & acc; at[arm, "rc"] = len(V); V += [right + .5 * ~acc, np.ones(len(P))]
    S = bt.sums(np.array(V)); q = {k: lang_mean(V, S, bt.ix, a, a + 1) for k, a in at.items()}
    for ru in "ABCD":
        for arm in ("text", "image_rerun", "image_archive"): put("E1", name, f"score-averaged accuracy (%), {arm}", ru, *q[arm, ru], *cnt[arm])
        a, b = q["image_rerun", ru], q["text", ru]; put("E1", name, "score averaging, image minus text (pp)", ru, a[0] - b[0], a[1] - b[1])
        a, b = q["image_archive", ru], q["image_archive", "rc"]
        if ru != "D": put("E1", name, "averaging minus guessing on deferred pairs, archived images (pp)", ru, a[0] - b[0], a[1] - b[1], *cnt["image_archive"])
# ---- E3: transcription routes
SI = {r["rq0_id"]: r for r in table(LAB / "snippets_552_with_human_ratings.csv")}
for run, name in (("20261216_main", "Qwen2.5-VL-7B"), ("20261219_gemma4", "Gemma4-12B"), ("20261220_qwen3", "Qwen3-VL-8B")):
    d = pd.read_csv(PK / f"E2_E6/E3/runs/{run}/analysis_plus_dornfix/pair_level.csv", keep_default_na=False); d["m"] = pd.to_numeric(d.margin_x, errors="coerce")
    d["tie"] = (d.logit_status == "tie") * 1.; d["mis"] = (d.logit_status == "missing") * 1.; d["ok"] = ((d.logit_status == "ok") & (np.where(d.m > 0, d.X, d.Y) == d.human_preference)) * 1.; assert (d.ok == d.logit_correct.astype(int)).all()
    a = d.groupby(["route", "pair"])[["ok", "tie", "mis"]].mean(); info = d.drop_duplicates("pair").set_index("pair"); ids = sorted(info.index, key=lambda p: (LANGS.index(info.language[p]), p)); assert len(ids) == 883
    bt = Boot([dict(language=info.language[p], snippet_i=info.X[p], snippet_j=info.Y[p]) for p in ids]); V, at, cnt = [], {}, {}; first = d[d.groupby("route").repeat.transform("min") == d.repeat]
    for rt in a.index.get_level_values(0).unique():
        x = a.loc[rt].loc[ids]; f = first[first.route == rt]; cnt[rt] = (int(f.tie.sum()), int(f.mis.sum()))
        for ru, (u, w) in credit(x.ok.to_numpy(), x.tie.to_numpy(), x.mis.to_numpy()).items(): at[rt, ru] = len(V); V += [u, w]
    S = bt.sums(np.array(V)); q = {k: lang_mean(V, S, bt.ix, i, i + 1) for k, i in at.items()}
    for (rt, ru), (v, z) in q.items():
        put("E3", name, f"score-averaged accuracy (%), {rt}", ru, v, z, *cnt[rt])
        if rt != "image": put("E3", name, f"score averaging, {rt} minus image (pp)", ru, v - q["image", ru][0], z - q["image", ru][1], *cnt[rt], "rule D compares different pair subsets" if ru == "D" else "")
r = pd.DataFrame(out); r.to_csv(RUN / "analysis/e1_e3_scoring_sensitivity.csv", index=False, float_format="%.6g")
w = r[r.zero_in_interval != ""].copy(); w["t"] = [f"{a:.1f} [{b:.1f}, {c:.1f}]{'' if z else '*'}" for a, b, c, z in zip(w.value, w.ci_low, w.ci_high, w.zero_in_interval)]
print(w.pivot_table(index=["section", "model", "quantity"], columns="rule", values="t", aggfunc="first", sort=False).to_string()); print("E16_E1_E3_RULES_OK", len(r))
