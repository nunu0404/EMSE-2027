#!/usr/bin/env python3
"""E14 A09 - prompt-wording range: P0/P1/P2/P3 re-scored on the corrected labels (exploratory / post hoc).

Source run (read only): results/prompt_variants/ (Qwen2.5-VL-7B and Gemma4-12B, RQ2 baseline rendering, 1,000 pairs
per language, both orders; P0 = archived RQ2 baseline calls). Loading, parsing and the pair-level definitions are the
source code's own (code/analyze_prompt_variants.py, a copy whose two P0 input paths point to the identical
archived files in original_archive/, imported; its main() is never called, so nothing is
written to the source folder).

Label rule (E7 dornfix rule): labels_dorn_corrected/rq2_pairs_3000_seed42.csv; the 62 Java pairs with corrected
|dz| < 0.2 are removed from every measure (S, E, D, flips), kept Java pairs use the corrected preference; Python and
CUDA unchanged. Pairs: Java 938, Python 1,000, CUDA 1,000.

Metrics per model x prompt x language (+ equal-weight language mean 'pooled'):
  S swap error (= deferral: no accepted order-consistent verdict; parse failures count), split into conflict and
  parse failure; E effective accuracy (accepted and correct / N); K/V conditional accuracy; D order-averaged accuracy
  (source rule: c = (m_AB - m_BA)/2, c = 0 or missing = error) and D with 0.5 credit for c = 0 (E14 common tie rule,
  sensitivity here because no random-completion comparator is involved); RC = E + S/2.
Contrasts vs P0 (dS, dE, dD) and levels: paired snippet bootstrap of the source (seed 42, 10,000 replicates, product
weights, Java/Python/CUDA drawn in that order), weights built from the corrected pair file (as in the E7 dornfix
re-scoring). Fixed-order flips vs P0: source rule (pairs with a parse failure in either condition excluded),
restricted to the kept pairs.
Identity check: the same code run on labels_dorn_corrected/original/ (= the source pair file) must reproduce
results/prompt_variants/summary/{cell_metrics,paired_contrasts,flip_rates}.csv.
Comparison: fixed-order flips of display changes for the same two judges from the E7 grid
(E7 .../20261217_other_models/analysis_dornfix/flips_lenient/flips_by_group.csv, language mean).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
OUT = RUN / "analysis/A09"
SRC = ROOT / "results/prompt_variants"
LAB = ROOT / "labels_dorn_corrected"
E7_FLIPS = ROOT / "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/analysis_dornfix/flips_lenient/flips_by_group.csv"

spec = importlib.util.spec_from_file_location("pv", RUN / "code/analyze_prompt_variants.py")
PV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PV)
assert PV.X == SRC, PV.X
LANGS = PV.LANGUAGES
PROMPTS = PV.PROMPTS
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def score(calls: pd.DataFrame, pairs: pd.DataFrame):
    keep = set(pairs.protocol_pair_id)
    calls = calls[calls.pair_id.isin(keep)].copy()
    pl = PV.pair_level(calls, pairs)
    assert pl.human_preference.notna().all()
    W = PV.bootstrap_weights(pairs)
    nper = pairs.groupby("language").size().to_dict()
    pl["acc_half"] = pl.d_correct.astype(float) + 0.5 * (pl.c == 0)
    pl["rc"] = pl.correct_valid.astype(float) + 0.5 * pl.invalid.astype(float)
    cell, con, reps = [], [], {}
    lvl_cols = {"swap_error": "invalid", "effective_accuracy": "correct_valid", "order_avg_accuracy": "d_correct",
                "order_avg_accuracy_tie_half": "acc_half", "random_completion": "rc",
                "swap_conflict": None, "swap_parse_fail": "parse_fail_pair"}
    for mk in PV.MODELS:
        for pid in PROMPTS:
            boots = {}
            for lang in LANGS:
                g = pl[(pl.model_key == mk) & (pl.prompt_id == pid) & (pl.language == lang)]
                assert len(g) == nper[lang], (mk, pid, lang, len(g))
                ids, pw, pw_sum, nsn = W[lang]
                g = g.set_index("pair_id").loc[ids]
                cg = calls[(calls.model_key == mk) & (calls.prompt_id == pid) & (calls.language == lang)]
                rec = {"model_key": mk, "model": PV.MODELS[mk][0], "prompt_id": pid, "language": lang,
                       "n_pairs": len(g), "n_calls": len(cg), "valid_pairs": int(g.valid.sum()),
                       "valid_accuracy": 100 * g.correct_valid.sum() / g.valid.sum(),
                       "parse_fail_calls": int(cg.parsed_choice.isna().sum()),
                       "c_zero_pairs": int((g.c == 0).sum()), "c_missing_pairs": int(g.c.isna().sum())}
                for m, col in lvl_cols.items():
                    v = ((g.invalid & ~g.parse_fail_pair) if col is None else g[col]).to_numpy(float)
                    rec[m] = 100 * v.mean()
                    b = 100 * (pw @ v) / pw_sum
                    boots[(m, lang)] = b
                    rec[m + "_lo"], rec[m + "_hi"] = np.percentile(b, [2.5, 97.5])
                kv = 100 * (pw @ g.correct_valid.to_numpy(float)) / (pw @ g.valid.to_numpy(float))
                boots[("valid_accuracy", lang)] = kv
                rec["valid_accuracy_lo"], rec["valid_accuracy_hi"] = np.percentile(kv, [2.5, 97.5])
                cell.append(rec)
                reps[(mk, pid, lang)] = g
            pooled = {"model_key": mk, "model": PV.MODELS[mk][0], "prompt_id": pid, "language": "pooled"}
            sub = [r for r in cell if r["model_key"] == mk and r["prompt_id"] == pid and r["language"] in LANGS]
            pooled["n_pairs"] = sum(r["n_pairs"] for r in sub)
            for k in ("n_calls", "valid_pairs", "parse_fail_calls", "c_zero_pairs", "c_missing_pairs"):
                pooled[k] = sum(r[k] for r in sub)
            for m in list(lvl_cols) + ["valid_accuracy"]:
                pooled[m] = np.mean([r[m] for r in sub])
                b = np.mean([boots[(m, l)] for l in LANGS], axis=0)
                pooled[m + "_lo"], pooled[m + "_hi"] = np.percentile(b, [2.5, 97.5])
            cell.append(pooled)
    # contrasts vs P0 (source method)
    metric_cols = {"swap_error": "invalid", "effective_accuracy": "correct_valid", "order_avg_accuracy": "d_correct",
                   "order_avg_accuracy_tie_half": "acc_half"}
    for mk in PV.MODELS:
        for pid in PV.VARIANTS:
            rb = {}
            for lang in LANGS:
                ids, pw, pw_sum, _ = W[lang]
                v, z = reps[(mk, pid, lang)], reps[(mk, "P0", lang)]
                for metric, col in metric_cols.items():
                    diff = v[col].to_numpy(float) - z[col].to_numpy(float)
                    rep = 100 * (pw @ diff) / pw_sum
                    rb[(metric, lang)] = rep
                    lo, hi = np.percentile(rep, [2.5, 97.5])
                    con.append({"model_key": mk, "model": PV.MODELS[mk][0], "prompt_id": pid, "language": lang,
                                "metric": metric, "delta_pp": 100 * diff.mean(), "ci_low": lo, "ci_high": hi})
            for metric in metric_cols:
                rep = np.mean([rb[(metric, l)] for l in LANGS], axis=0)
                point = np.mean([r["delta_pp"] for r in con if r["model_key"] == mk and r["prompt_id"] == pid
                                 and r["metric"] == metric and r["language"] in LANGS])
                lo, hi = np.percentile(rep, [2.5, 97.5])
                con.append({"model_key": mk, "model": PV.MODELS[mk][0], "prompt_id": pid, "language": "pooled",
                            "metric": metric, "delta_pp": point, "ci_low": lo, "ci_high": hi})
    # flips (source rule)
    flips = []
    for mk in PV.MODELS:
        for pid in PV.VARIANTS:
            sub = []
            for lang in LANGS:
                rec = {"model_key": mk, "model": PV.MODELS[mk][0], "prompt_id": pid, "language": lang}
                for order in ("AB", "BA"):
                    s = calls[(calls.model_key == mk) & (calls.language == lang) & (calls.order == order)]
                    a = s[s.prompt_id == "P0"].set_index("pair_id").selected
                    b = s[s.prompt_id == pid].set_index("pair_id").selected
                    j = pd.concat([a.rename("p0"), b.rename("v")], axis=1)
                    ok = j.p0.notna() & j.v.notna()
                    rec[f"flip_{order}"] = 100 * (j.p0[ok] != j.v[ok]).mean()
                    rec[f"n_used_{order}"] = int(ok.sum())
                    rec[f"n_excluded_{order}"] = int((~ok).sum())
                rec["flip_median"] = float(np.median([rec["flip_AB"], rec["flip_BA"]]))
                flips.append(rec)
                sub.append(rec)
            rec = {"model_key": mk, "model": PV.MODELS[mk][0], "prompt_id": pid, "language": "pooled"}
            for k in ["flip_AB", "flip_BA", "flip_median"]:
                rec[k] = float(np.mean([r[k] for r in sub]))
            for k in ["n_used_AB", "n_excluded_AB", "n_used_BA", "n_excluded_BA"]:
                rec[k] = int(sum(r[k] for r in sub))
            flips.append(rec)
    return pd.DataFrame(cell), pd.DataFrame(con), pd.DataFrame(flips), pl, W


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("E14 A09 (exploratory/post hoc): prompt-variant runs re-scored on labels_dorn_corrected/ (E7 dornfix rule)")
    calls = PV.load_calls()
    log(f"calls loaded: {len(calls)} (P0 rows include only condition {PV.CONDITION})")
    # ---- identity on the original labels
    orig = pd.read_csv(LAB / "original/rq2_pairs_3000_seed42.csv")
    cm0, con0, fl0, _, W0 = score(calls, orig)
    src_cm = pd.read_csv(SRC / "summary/cell_metrics.csv")
    src_con = pd.read_csv(SRC / "summary/paired_contrasts.csv")
    src_fl = pd.read_csv(SRC / "summary/flip_rates.csv")
    worst = 0.0
    for r in src_cm.itertuples():
        m = cm0[(cm0.model_key == r.model_key) & (cm0.prompt_id == r.prompt_id) & (cm0.language == r.language)].iloc[0]
        for c in ("valid_accuracy", "effective_accuracy", "swap_error", "order_avg_accuracy", "swap_conflict", "swap_parse_fail"):
            worst = max(worst, abs(getattr(r, c) - m[c]))
    for r in src_con.itertuples():
        m = con0[(con0.model_key == r.model_key) & (con0.prompt_id == r.prompt_id) & (con0.language == r.language)
                 & (con0.metric == r.metric)].iloc[0]
        worst = max(worst, abs(r.delta_pp - m.delta_pp), abs(r.ci_low - m.ci_low), abs(r.ci_high - m.ci_high))
    for r in src_fl.itertuples():
        m = fl0[(fl0.model_key == r.model_key) & (fl0.prompt_id == r.prompt_id) & (fl0.language == r.language)].iloc[0]
        worst = max(worst, abs(r.flip_AB - m.flip_AB), abs(r.flip_BA - m.flip_BA), abs(r.flip_median - m.flip_median))
    log(f"identity run (original labels) vs source summary/*.csv: {len(src_cm)} cells, {len(src_con)} contrasts, "
        f"{len(src_fl)} flip rows; max |dev| = {worst:.3g}")
    assert worst < 1e-9, worst

    # ---- corrected
    corr = pd.read_csv(LAB / "rq2_pairs_3000_seed42.csv")
    log(f"corrected pair file: {len(corr)} pairs " + str(corr.groupby("language").size().to_dict()))
    cm, con, fl, pl, W = score(calls, corr)
    log("bootstrap snippets per language (original -> corrected): "
        + ", ".join(f"{l} {W0[l][3]} -> {W[l][3]}" for l in LANGS))
    cm.to_csv(OUT / "cell_metrics_corrected.csv", index=False)
    con.to_csv(OUT / "paired_contrasts_corrected.csv", index=False)
    fl.to_csv(OUT / "flip_rates_corrected.csv", index=False)
    pl.to_csv(OUT / "pair_level_corrected.csv", index=False)

    # before/after the label correction (pooled + per language)
    on = []
    for r in cm.itertuples():
        o = cm0[(cm0.model_key == r.model_key) & (cm0.prompt_id == r.prompt_id) & (cm0.language == r.language)].iloc[0]
        on.append({"model": r.model, "prompt_id": r.prompt_id, "language": r.language,
                   "S_old": o.swap_error, "S_new": r.swap_error, "E_old": o.effective_accuracy,
                   "E_new": r.effective_accuracy, "D_old": o.order_avg_accuracy, "D_new": r.order_avg_accuracy,
                   "KV_old": o.valid_accuracy, "KV_new": r.valid_accuracy})
    pd.DataFrame(on).to_csv(OUT / "old_vs_new.csv", index=False)

    # robustness summary: range over the four wordings, flips vs display flips
    rob = []
    for mk, g in cm[cm.language == "pooled"].groupby("model_key", sort=False):
        f = fl[(fl.model_key == mk) & (fl.language == "pooled")]
        fa = fl[(fl.model_key == mk) & (fl.language != "pooled")]
        rec = {"model": g.model.iloc[0]}
        for m in ("swap_error", "order_avg_accuracy", "order_avg_accuracy_tie_half", "effective_accuracy",
                  "valid_accuracy", "random_completion"):
            rec[m + "_min"] = g[m].min()
            rec[m + "_max"] = g[m].max()
            rec[m + "_argmin"] = g.prompt_id[g[m].idxmin()]
            rec[m + "_argmax"] = g.prompt_id[g[m].idxmax()]
        rec["flip_pooled_min"] = f[["flip_AB", "flip_BA"]].min().min()
        rec["flip_pooled_max"] = f[["flip_AB", "flip_BA"]].max().max()
        rec["flip_median_pooled_min"] = f.flip_median.min()
        rec["flip_median_pooled_max"] = f.flip_median.max()
        rec["flip_any_language_order_min"] = fa[["flip_AB", "flip_BA"]].min().min()
        rec["flip_any_language_order_max"] = fa[["flip_AB", "flip_BA"]].max().max()
        rob.append(rec)
    rob = pd.DataFrame(rob)
    rob.to_csv(OUT / "wording_range_summary.csv", index=False)
    e7 = pd.read_csv(E7_FLIPS)
    e7 = e7[(e7.language == "equal_weight_mean") & (e7.measure == "fixed_order_flip")]
    e7.to_csv(OUT / "display_flips_E7_reference.csv", index=False)

    # ---- log
    log("\n== pooled (equal-weight language mean), corrected labels; old (original labels) in parentheses")
    for r in cm[cm.language == "pooled"].itertuples():
        o = cm0[(cm0.model_key == r.model_key) & (cm0.prompt_id == r.prompt_id) & (cm0.language == "pooled")].iloc[0]
        log(f"{r.model:14s} {r.prompt_id}: S {r.swap_error:5.1f} [{r.swap_error_lo:5.1f}, {r.swap_error_hi:5.1f}] "
            f"({o.swap_error:5.1f}) | E {r.effective_accuracy:5.1f} ({o.effective_accuracy:5.1f}) | "
            f"D {r.order_avg_accuracy:5.1f} [{r.order_avg_accuracy_lo:5.1f}, {r.order_avg_accuracy_hi:5.1f}] "
            f"({o.order_avg_accuracy:5.1f}) | D tie0.5 {r.order_avg_accuracy_tie_half:5.1f} | K/V {r.valid_accuracy:5.1f} "
            f"| RC {r.random_completion:5.1f}")
    log("\n== contrasts vs P0, pooled (corrected)")
    for r in con[con.language == "pooled"].itertuples():
        log(f"{r.model:14s} {r.prompt_id} {r.metric:28s} {r.delta_pp:+6.1f} [{r.ci_low:+6.1f}, {r.ci_high:+6.1f}]")
    log("\n== fixed-order flips vs P0 (corrected pair set), AB / BA / median, %")
    for r in fl.itertuples():
        log(f"{r.model:14s} {r.prompt_id} {r.language:6s} {r.flip_AB:5.1f} / {r.flip_BA:5.1f} / {r.flip_median:5.1f} "
            f"(excluded {r.n_excluded_AB}/{r.n_excluded_BA})")
    log("\n== wording range (pooled)")
    log(rob.round(2).T.to_string())
    log("\n== display-change fixed-order flips, E7 grid, lenient, language mean (comparison)")
    for r in e7.itertuples():
        log(f"{r.model:14s} {r.group:22s} {r.value_pct:5.1f} [{r.lo:5.1f}, {r.hi:5.1f}]")
    log("\nA09_OK")
    (OUT / "validation.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
