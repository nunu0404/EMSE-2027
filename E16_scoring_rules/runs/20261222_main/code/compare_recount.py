#!/usr/bin/env python3
"""Compare analysis/recount.csv with the result files of E14 A01, E15 C1 and E15 C4 -> analysis/recount_comparison.csv"""
import csv
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; PK = EXP
d = pd.read_csv(RUN / "analysis/recount.csv", keep_default_na=False); num = lambda c: pd.to_numeric(d[c], errors="coerce")
for c in ("numerator", "denominator", "value", "ci_low", "ci_high"): d[c] = num(c)
d["reference_value"] = np.nan; d["reference_ci_low"] = np.nan; d["reference_ci_high"] = np.nan; d["reference_source"] = ""; d["compared_field"] = ""
M = {"Qwen2.5": "Qwen2.5-VL-7B", "Qwen3": "Qwen3-VL-8B", "Gemma-3": "Gemma-3-12B", "Gemma4": "Gemma4-12B", "InternVL3.5": "InternVL3.5-8B"}


def ref(mask, field, v, src, lo=np.nan, hi=np.nan):
    i = d.index[mask]; assert len(i) == 1, (len(i), src, v); i = i[0]
    d.loc[i, ["reference_value", "reference_ci_low", "reference_ci_high"]] = [float(v), float(lo), float(hi)]; d.loc[i, "reference_source"] = src; d.loc[i, "compared_field"] = field


P = "pooled pairs"
def m(item, model, parser, qty, group="", agg=P): return d.item.str.startswith(item) & (d.model == model) & (d.parser == parser) & (d.quantity == qty) & (d.group == group) & (d.language_aggregation == agg)


# 1: agreement of the two deferral sets (E15 C1)
c1 = pd.read_csv(PK / "E15_supplement/runs/20261221_main/analysis/C1_agreement_coverage/agreement_recount.csv"); c1 = c1[c1.scope == "pooled"].set_index("judge")
kk = dict(qwen="Qwen2.5-VL-7B", qwen3="Qwen3-VL-8B", gemma="Gemma-3-12B", gemma4="Gemma4-12B", internvl3_5="InternVL3.5-8B"); A = "archive verdict"; src = "E15 C1 agreement_recount.csv"
for j, r in c1.iterrows():
    j = kk[j]
    ref(m("1", j, A, "entered deferral (text accepted, image deferred)"), "numerator", r.text_only_accept, src); ref(m("1", j, A, "left deferral (text deferred, image accepted)"), "numerator", r.image_only_accept, src)
    ref(m("1", j, A, "Cohen kappa of the two deferral sets"), "value", r.kappa, src, r.lo, r.hi); ref(m("1", j, A, "expected pairs deferred in one format only under independence"), "value", r.expected_discordance, src)
# 2: transitions (E14 A01)
for lab, f in (("single-line", "strict"), ("last-verdict", "lenient")):
    t = pd.read_csv(PK / f"E14_cpu_reanalyses/runs/20261220_main/analysis/A01/transitions_{f}.csv"); t = t[(t.family == "anchored") & (t.kind == "wrap_width")]; names = {"correct": "matches rating", "incorrect": "does not match", "deferred": "deferred"}
    for j in M.values():
        r = t[(t.model == j) & t.language.isin(["java", "python", "cuda"])]; assert len(r) == 3
        for a in names:
            for b in names: ref(m("2", j, lab, "3x3 cell", f"{names[a]} -> {names[b]}"), "numerator", r[f"{a}_to_{b}"].sum(), f"E14 A01 transitions_{f}.csv")
# 3: E15 C4
b = pd.read_csv(PK / "E15_supplement/runs/20261221_main/analysis/C4_row_gain/c4_reversal_by_row_gain.csv"); x = pd.read_csv(PK / "E15_supplement/runs/20261221_main/analysis/C4_row_gain/c4_bin_differences.csv")
BN = {"negative": "Fewer", "0": "Equal", "1-2": "1-2 more", "3+": "3+ more"}; q3 = "reversed among pairs accepted at both widths (%)"; LM = "equal-weight language mean"
for lab, f in (("single-line", "strict"), ("last-verdict", "lenient")):
    for r in b[(b.parser == f) & b.gain_bin.isin(BN) & (b.primary_bin.astype(str) == "True")].itertuples():
        if r.scope == "pooled_pairs":
            ref(m("3", r.model, lab, q3, BN[r.gain_bin]), "value", r.reversal_pct_of_accepted_both, "E15 C4 c4_reversal_by_row_gain.csv", r.reversal_lo, r.reversal_hi)
            i = d.index[m("3", r.model, lab, q3, BN[r.gain_bin])][0]; assert (d.numerator[i], d.denominator[i]) == (r.n_reversed, r.n_accepted_both), (r.model, r.gain_bin)
        elif r.scope == "language_equal_weight": ref(m("3", r.model, lab, q3, BN[r.gain_bin], LM), "value", r.reversal_pct_of_accepted_both, "E15 C4 c4_reversal_by_row_gain.csv", r.reversal_lo, r.reversal_hi)
    for r in x[(x.parser == f) & (x.outcome == "reversal_pct_of_accepted_both") & (x.bin_b == "negative") & x.bin_a.isin(BN)].itertuples():
        g = BN[r.bin_a] + " minus Fewer"; q = "difference in reversal rate (pp)"
        ref(m("3", r.model, lab, q, g), "value", r.pooled_pairs_diff_pp, "E15 C4 c4_bin_differences.csv", r.pooled_lo, r.pooled_hi); ref(m("3", r.model, lab, q, g, LM), "value", r.language_equal_weight_diff_pp, "E15 C4 c4_bin_differences.csv", r.lew_lo, r.lew_hi)
val = np.where(d.compared_field == "numerator", d.numerator, d.value); has = d.reference_source != ""; dv = np.abs(val - d.reference_value)
d["check"] = np.where(~has, "no earlier number", np.where(dv < 1e-6, "equal", "DIFFERENT")); d["largest_interval_gap_pp"] = np.maximum(np.abs(d.ci_low - d.reference_ci_low), np.abs(d.ci_high - d.reference_ci_high))
def verdict(r):
    if not np.isfinite(r.ci_low) or (" minus " not in r.group): return "count or rate; interval only" if np.isfinite(r.ci_low) else "count"
    s = "interval excludes 0" if r.ci_low > 0 or r.ci_high < 0 else "interval includes 0"; return f"{s}; Holm p {float(r.holm_p):.4f}"
d["evidence"] = d.apply(verdict, axis=1); d.to_csv(RUN / "analysis/recount_comparison.csv", index=False, float_format="%.6g")
print(d.check.value_counts().to_string()); print(d[d.check == "DIFFERENT"].to_string()); g = d[d.largest_interval_gap_pp.notna()]; print("interval ends compared", len(g), "largest gap", g.largest_interval_gap_pp.max()); print(g.sort_values("largest_interval_gap_pp").tail(4)[["item", "model", "group", "quantity", "parser", "ci_low", "ci_high", "reference_ci_low", "reference_ci_high"]].to_string())
f = g[g.group.str.contains(" minus ")]; s = lambda a, b: np.where(a > 0, 1, np.where(b < 0, -1, 0)); print("differences whose interval status changes with the seed:"); print(f[s(f.ci_low, f.ci_high) != s(f.reference_ci_low, f.reference_ci_high)][["model", "group", "parser", "language_aggregation", "value", "ci_low", "ci_high", "reference_ci_low", "reference_ci_high"]].to_string())
print("E16_COMPARE_OK" if (d.check != "DIFFERENT").all() else "E16_COMPARE_DIFF")
