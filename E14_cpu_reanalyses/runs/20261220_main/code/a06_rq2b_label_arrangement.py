#!/usr/bin/env python3
"""E14 A06 - RQ2b label arrangement (exploratory / post hoc re-analysis, no model call).

Reads (read only):
  E2 P0  (unchanged prompt)        E2_E6/E2/runs/20261217_p0_unchanged/analysis{,_lenient}_dornfix/
  E2 P0+ (added mapping sentence)  E2_E6/E2/runs/20261216_main/analysis{,_lenient}_dornfix/
  E13 API run                      E13_frontier_api/runs/20261219_api3/analysis/estimates.csv
Human reference: labels_dorn_corrected/E2_scoring_ONLY.csv (883 pairs; already used by the *_dornfix folders).

Outputs (analysis/A06/):
  accuracy_by_label_arrangement.csv  per condition x parser x judge x route x label placement:
      acceptance V/N, conditional accuracy K/V, random completion K/N + (1 - V/N)/2 and order-averaged
      (logit) accuracy, copied from the E2 summary.csv (ties = errors, the E2 rule), plus the order-averaged
      accuracy with exact-zero averaged margins given 0.5 credit (E14 common tie rule), recomputed here
      from pair_level.csv with the E2 bootstrap (seed 20261216, 10,000 replicates, same weight stream).
  placement_gap.csv                  averaged accuracy first=A minus first=B per condition x judge x route
      (both tie rules) with bootstrap intervals; 'mapping_followed' flag (see RULES below).
  format_x_position.csv              position and label effects per route and image - source (common-8 pairs)
      with Holm p (E2 family of 10 tests within each condition), both conditions, both parsers.
  e13_label_effects.csv              E13 label / position effects (equal-weight language mean), lenient primary
      and strict alongside, plus E (base) and E (label swap).
  validation.log                     reproduction of the E2 summary values from pair_level.csv.

RULES chosen where the protocol is silent (recorded in validation.log):
  * 'averaged accuracy' = E2 logit_average_accuracy_over_N (mean of the two code orders' verdict-logit margins
    with the label placement held fixed); the anchors 32.0 / 57.6 are this metric with ties as errors.
  * Tie rule: E14 common rule gives exact-zero averaged margins 0.5 credit when chance / random completion is
    the comparator; both columns are reported, the 0.5-credit column is labelled primary.
  * A judge x route 'does not follow the printed mapping' in a condition when the averaged accuracy with
    first=A minus first=B (0.5-tie rule) has a 95% interval excluding 0 (a judge that maps the returned letter
    to the snippet carrying it is invariant to which letter is printed first).
  * Primary parser: strict (E2 protocol); lenient alongside.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
OUT = RUN / "analysis/A06"
E2R = ROOT / "E2_E6/E2/runs"
COND = {"P0": E2R / "20261217_p0_unchanged", "P0+": E2R / "20261216_main"}
E13 = ROOT / "E13_frontier_api/runs/20261219_api3/analysis/estimates.csv"
LABELS = ROOT / "labels_dorn_corrected/E2_scoring_ONLY.csv"
sys.path.insert(0, str(ROOT / "E2_E6/common"))
import stats as S  # noqa: E402  (read-only import: snippet clusters, pair weights, Holm)

MODELS = ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B",
         "internvl3_5": "InternVL3.5-8B", "opus55": "Opus 5.5", "haiku55": "Haiku 5.5", "sol62": "Sol (GPT-6.2)"}
LANGS = ["java", "python", "cuda"]
ROUTES = ["image", "source"]
PLACE = {"first=A": (0, 3), "first=B": (1, 2)}   # cells XY_A, XY_B, YX_A, YX_B (e2_lib.CELLS order)
CELLN = ["XY_A", "XY_B", "YX_A", "YX_B"]
METRICS = ["acceptance_V_over_N", "conditional_accuracy_K_over_V",
           "random_completion_K_over_N_plus_half_rejected", "logit_average_accuracy_over_N"]

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


def design_order(cond_dir: Path) -> pd.DataFrame:
    """Analysed pairs in E2 design order (jobs.csv order restricted to the label file)."""
    jobs = pd.read_csv(ROOT / "E2_E6/E2/jobs.csv")
    d = (jobs[(jobs.order == "AB") & (jobs.first_label == "A") & (jobs.route == "image")]
         [["pair", "language", "first", "second"]].rename(columns={"first": "X", "second": "Y"})
         .reset_index(drop=True))
    key = pd.read_csv(LABELS).rename(columns={"protocol_pair_id": "pair"})
    d = d.merge(key[["pair", "human_preference"]], on="pair", validate="one_to_one")
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log("E14 A06 (exploratory/post hoc). Parser primary: strict. Tie rule primary: 0.5 credit.")
    cl = S.snippet_clusters()
    rows_acc, rows_gap, rows_fp = [], [], []
    max_dev = 0.0
    for cond, cdir in COND.items():
        d = design_order(cdir)
        N = len(d)
        assert N == 883, N
        d["cX"] = d.X.map(cl).to_numpy()
        d["cY"] = d.Y.map(cl).to_numpy()
        rng = np.random.default_rng(S.SEED)
        lang_idx = {l: np.where(d.language.to_numpy() == l)[0] for l in LANGS}
        W = {l: S.pair_weights(d.cX.to_numpy()[ix], d.cY.to_numpy()[ix], rng, S.B) for l, ix in lang_idx.items()}

        def est(values):
            per = {}
            for l, ix in lang_idx.items():
                v = values[ix]
                ok = ~np.isnan(v)
                per[l] = (v[ok].mean(), S.wmean(v, W[l]))
            pt = np.mean([per[l][0] for l in LANGS])
            bt = np.mean([per[l][1] for l in LANGS], axis=0)
            return pt, bt

        hp_is_x = (d.human_preference == d.X).to_numpy()
        pl = pd.read_csv(cdir / "analysis_dornfix/pair_level.csv", low_memory=False)
        summ = {p: pd.read_csv(cdir / f"{'analysis' if p == 'strict' else 'analysis_lenient'}_dornfix/summary.csv")
                for p in ("strict", "lenient")}
        adopt = pd.read_csv(cdir / "analysis_dornfix/adoption.csv")
        for model in MODELS:
            g = pl[pl.model == model].set_index("pair").loc[d.pair]
            assert len(g) == N
            for route in ROUTES:
                m = np.column_stack([g[f"{route}_{c}_marginX"].to_numpy(float) for c in CELLN])
                acc = {}
                for plc, (c1, c2) in PLACE.items():
                    ms = (m[:, c1] + m[:, c2]) / 2
                    miss = np.isnan(ms)
                    tie = ~miss & (ms == 0)
                    corr = ~miss & ~tie & ((ms > 0) == hp_is_x)
                    v_err = corr * 1.0                      # ties and missing = errors (E2 rule)
                    v_half = corr * 1.0 + tie * 0.5         # ties 0.5 credit (E14 common rule); missing = error
                    pe, be = est(v_err)
                    ph, bh = est(v_half)
                    acc[plc] = (be, bh, pe, ph)
                    # reproduce the E2 summary row (ties as errors) -> validation of the weight stream
                    srow = summ["strict"][(summ["strict"].model == model) & (summ["strict"].route == route)
                                          & (summ["strict"].metric == f"logit_average_accuracy_over_N[{plc}]")
                                          & (summ["strict"].language == "all")].iloc[0]
                    lo, hi = S.ci(be * 100)
                    dev = max(abs(pe * 100 - srow.estimate), abs(lo - srow.ci95_lo), abs(hi - srow.ci95_hi))
                    max_dev = max(max_dev, dev)
                    ad = adopt[(adopt.model == model) & (adopt.route == route) & (adopt.label_placement == plc)
                               & (adopt.language == "all")].iloc[0]
                    assert int(tie.sum()) == ad.logit_tie and int(corr.sum()) == ad.logit_correct, (model, route, plc)
                    for parser in ("strict", "lenient"):
                        s = summ[parser]
                        rec = {"condition": cond, "parser": parser, "model": model, "judge": NAMES[model],
                               "route": route, "label_placement": plc, "n_pairs": N}
                        for met in METRICS:
                            r = s[(s.model == model) & (s.route == route) & (s.metric == f"{met}[{plc}]")
                                  & (s.language == "all")].iloc[0]
                            rec[met] = r.estimate
                            rec[met + "_lo"] = r.ci95_lo
                            rec[met + "_hi"] = r.ci95_hi
                            if met == "conditional_accuracy_K_over_V":
                                rec["n_accepted"] = int(r.n_pairs_in_sample)
                        hl, hh = S.ci(bh * 100)
                        rec["averaged_accuracy_tie_half"] = ph * 100
                        rec["averaged_accuracy_tie_half_lo"] = hl
                        rec["averaged_accuracy_tie_half_hi"] = hh
                        rec["logit_ties_pooled"] = int(tie.sum())
                        rec["logit_missing_pooled"] = int(miss.sum())
                        rows_acc.append(rec)
                # placement gap (first=A minus first=B), same replicates
                for rule, k in (("ties_as_errors", 0), ("tie_half", 1)):
                    diff_b = (acc["first=A"][k] - acc["first=B"][k]) * 100
                    diff_p = (acc["first=A"][k + 2] - acc["first=B"][k + 2]) * 100
                    lo, hi = S.ci(diff_b)
                    rows_gap.append({"condition": cond, "model": model, "judge": NAMES[model], "route": route,
                                     "tie_rule": rule,
                                     "averaged_acc_firstA": acc["first=A"][k + 2] * 100,
                                     "averaged_acc_firstB": acc["first=B"][k + 2] * 100,
                                     "gap_A_minus_B_pp": diff_p, "gap_lo": lo, "gap_hi": hi,
                                     "bootstrap_p": S.boot_p(diff_b)})
        # format x position and label effects
        for parser in ("strict", "lenient"):
            s = summ[parser]
            for model in MODELS:
                for eff in ("position_effect", "label_effect"):
                    rec = {"condition": cond, "parser": parser, "model": model, "judge": NAMES[model], "effect": eff}
                    for route, metric in (("image", eff), ("source", eff), ("image", eff + "_common8"),
                                          ("source", eff + "_common8"), ("image_minus_source", eff)):
                        r = s[(s.model == model) & (s.route == route) & (s.metric == metric) & (s.language == "all")].iloc[0]
                        tag = route if not metric.endswith("common8") else route + "_common8"
                        rec[tag] = r.estimate
                        rec[tag + "_lo"] = r.ci95_lo
                        rec[tag + "_hi"] = r.ci95_hi
                        rec[tag + "_n"] = int(r.n_pairs_in_sample)
                        if route == "image_minus_source":
                            rec["holm_p"] = r.holm_p
                            rec["bootstrap_p"] = r.bootstrap_p
                    rows_fp.append(rec)

    acc = pd.DataFrame(rows_acc)
    gap = pd.DataFrame(rows_gap)
    gap_half = gap[gap.tie_rule == "tie_half"].copy()
    flag = ~((gap_half.gap_lo > 0) | (gap_half.gap_hi < 0))
    gap["mapping_followed"] = pd.Series(flag, index=gap_half.index).reindex(gap.index).astype(object)
    fp = pd.DataFrame(rows_fp)
    acc.to_csv(OUT / "accuracy_by_label_arrangement.csv", index=False)
    gap.to_csv(OUT / "placement_gap.csv", index=False)
    fp.to_csv(OUT / "format_x_position.csv", index=False)

    # E13 label effects
    e = pd.read_csv(E13)
    e = e[e.language == "equal_weight_mean"]
    rows = []
    for (model, parser), g in e.groupby(["model", "parser"], sort=False):
        rec = {"model": model, "judge": NAMES.get(model, model), "kind": g.kind.iloc[0], "parser": parser,
               "primary_parser": bool(g.primary_parser.iloc[0])}
        for est_name in ("label_effect", "position_effect", "base:E", "labelswap:E"):
            r = g[g.estimand == est_name]
            if len(r):
                r = r.iloc[0]
                rec[est_name] = r.estimate
                rec[est_name + "_lo"] = r.ci95_lo
                rec[est_name + "_hi"] = r.ci95_hi
                if est_name in ("label_effect", "position_effect"):
                    rec[est_name + "_holm_p"] = r.holm_p_primary
        rows.append(rec)
    e13 = pd.DataFrame(rows)
    e13.to_csv(OUT / "e13_label_effects.csv", index=False)

    # ---------- log headline
    log(f"weight-stream reproduction of E2 logit accuracy (ties as errors), max |dev| point/CI = {max_dev:.3g} pp")
    assert max_dev < 1e-9, max_dev
    pd.set_option("display.width", 250)
    a = acc[(acc.parser == "strict")]
    log("\n== averaged / conditional accuracy by label placement (strict; % ; all languages, equal weight)")
    for r in a.itertuples():
        log(f"{r.condition:4s} {r.judge:15s} {r.route:6s} {r.label_placement}: V/N {r.acceptance_V_over_N:5.1f} | "
            f"K/V {r.conditional_accuracy_K_over_V:5.1f} [{r.conditional_accuracy_K_over_V_lo:5.1f}, "
            f"{r.conditional_accuracy_K_over_V_hi:5.1f}] | RC {r.random_completion_K_over_N_plus_half_rejected:5.1f} | "
            f"avg(ties err) {r.logit_average_accuracy_over_N:5.1f} [{r.logit_average_accuracy_over_N_lo:5.1f}, "
            f"{r.logit_average_accuracy_over_N_hi:5.1f}] | avg(tie 0.5) {r.averaged_accuracy_tie_half:5.1f} "
            f"[{r.averaged_accuracy_tie_half_lo:5.1f}, {r.averaged_accuracy_tie_half_hi:5.1f}] | ties {r.logit_ties_pooled}")
    log("\n== placement gap, averaged accuracy first=A minus first=B (pp)")
    for r in gap.itertuples():
        log(f"{r.condition:4s} {r.judge:15s} {r.route:6s} {r.tie_rule:14s} A {r.averaged_acc_firstA:5.1f} B "
            f"{r.averaged_acc_firstB:5.1f} gap {r.gap_A_minus_B_pp:+6.1f} [{r.gap_lo:+6.1f}, {r.gap_hi:+6.1f}]"
            + ("" if pd.isna(r.mapping_followed) else f" mapping_followed={bool(r.mapping_followed)}"))
    log("\n== format x position (strict): position effect source / image / image-source (common 8), Holm p")
    for r in fp[(fp.parser == "strict") & (fp.effect == "position_effect")].itertuples():
        log(f"{r.condition:4s} {r.judge:15s} source {r.source:+6.1f} image {r.image:+6.1f} "
            f"image-source {r.image_minus_source:+6.1f} [{r.image_minus_source_lo:+6.1f}, {r.image_minus_source_hi:+6.1f}] "
            f"Holm p {r.holm_p:.3f} n {r.image_minus_source_n}")
    log("\n== E13 label effects (equal-weight language mean)")
    for r in e13.itertuples():
        log(f"{r.judge:15s} {r.parser:7s} primary={r.primary_parser} label {r.label_effect:+6.2f} "
            f"[{r.label_effect_lo:+6.2f}, {r.label_effect_hi:+6.2f}] Holm p {r.label_effect_holm_p} | "
            f"position {r.position_effect:+6.2f}")
    log("\nA06_OK")
    (OUT / "validation.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
