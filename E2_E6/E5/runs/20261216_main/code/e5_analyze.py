#!/usr/bin/env python3
"""E5 analysis: which display of the same code is chosen consistently.

  e5_analyze.py [--raw DIR] [--out DIR] [--parser strict|lenient] [--reps N]

No human ground truth is used.  Reads raw/<model>__e5_calls.jsonl and the audit CSVs.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E5 = RUN.parents[1]
sys.path.insert(0, str(E5.parent / "common"))
import stats as S  # noqa: E402

PKG = Path(_REPRO_ROOT + "/original_archive")
MODELS = ["qwen", "gemma4"]
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma-4-12B", "qwen3": "Qwen3-VL-8B",
         "gemma": "Gemma-3-12B", "internvl3_5": "InternVL3.5-8B"}
LANGS = ["java", "python", "cuda"]
FACTORS = ["theme", "font", "wrap", "no_indent", "no_blank_lines", "gaussian_sigma_4", "composite"]
FLABEL = {"theme": "Theme: Monokai dark $\\rightarrow$ Friendly light", "font": "Font: 20 $\\rightarrow$ 24 px",
          "wrap": "Wrap: 80 $\\rightarrow$ 60 columns", "no_indent": "Indentation removed",
          "no_blank_lines": "Blank lines removed", "gaussian_sigma_4": "Gaussian blur, $\\sigma=4$",
          "composite": "Composite (golden $\\rightarrow$ ugly\\_gold)"}
CATS = ["baseline_consistent", "changed_consistent", "order_discordant", "parse_failure"]
ARCHIVE = PKG / ("results/rq3_content_vs_appearance/raw_inference/raw/"
                 "Qwen__Qwen2.5-VL-7B-Instruct__image_only__promptB__seed42__full_20260721.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RUN / "raw")
    ap.add_argument("--out", type=Path, default=RUN / "analysis")
    ap.add_argument("--audit", type=Path, default=RUN / "audit")
    ap.add_argument("--parser", choices=["strict", "lenient"], default="strict")
    ap.add_argument("--reps", type=int, default=S.B)
    ap.add_argument("--models", default="qwen,gemma4",
                    help="comma-separated; default is the frozen primary pair")
    args = ap.parse_args()
    global MODELS
    MODELS = args.models.split(",")
    out = args.out if args.parser == "strict" else args.out.with_name(args.out.name + "_lenient")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "validation.log", "w")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(msg + "\n")

    jobs = pd.read_csv(E5 / "jobs.csv")
    assert len(jobs) == 4200 and not jobs.duplicated(["source_id", "factor", "order"]).any()
    units = jobs[jobs.order == "AB"][["source_id", "language", "factor"]].reset_index(drop=True)
    assert len(units) == 2100 and (units.groupby(["factor", "language"]).size() == 100).all()
    assert units.groupby("factor").source_id.apply(lambda s: tuple(sorted(s))).nunique() == 1
    fa = pd.read_csv(args.audit / "file_pixel_audit.csv")
    units = units.merge(fa[["source_id", "factor", "file_hash_equal", "rgb_size_equal",
                            "rgb_pixels_equal"]], on=["source_id", "factor"], validate="one_to_one")
    log("file-hash-identical displays per factor: "
        + str(units[units.file_hash_equal].groupby("factor").size().to_dict()))
    assert units[units.file_hash_equal].groupby("factor").size().to_dict() == {
        "no_blank_lines": 54, "no_indent": 3}, "expected 54 + 3 identical files"
    expected = set(jobs.source_id + "|" + jobs.factor + "|" + jobs.order)
    choice_col = "strict_choice" if args.parser == "strict" else "lenient_choice"

    pair_rows, val_rows, excl = [], [], []
    for model in MODELS:
        path = args.raw / f"{model}__e5_calls.jsonl"
        if not path.exists():
            continue
        df = pd.DataFrame([json.loads(line) for line in open(path)])
        ids = set(df.call_id)
        errp = args.raw / f"{model}__e5_calls.errors.jsonl"
        v = {"model": model, "calls": len(df), "duplicate_calls": int(df.call_id.duplicated().sum()),
             "missing_calls": len(expected - ids), "unexpected_calls": len(ids - expected),
             "error_log_lines": sum(1 for _ in open(errp)) if errp.exists() else 0,
             "label_sequence_not_AB": int((df.input_label_sequence != "AB").sum()),
             "calls_without_2_image_runs": int((df.image_token_runs.map(len) != 2).sum()),
             "strict_invalid_calls": int(df.strict_choice.isna().sum()),
             "lenient_invalid_calls": int(df.lenient_choice.isna().sum()),
             "reached_max_new_tokens": int(df.reached_max_new_tokens.sum()),
             "logit_missing_calls": int(df.effective_margin.isna().sum())}
        val_rows.append(v)
        if v["duplicate_calls"] or v["unexpected_calls"] or v["label_sequence_not_AB"]:
            raise RuntimeError(f"inconsistent call set: {v}")
        pa = pd.read_csv(args.audit / f"processor_audit_{model}.csv")
        u = units.merge(pa[["source_id", "factor", "processor_output_equal"]],
                        on=["source_id", "factor"], validate="one_to_one")
        ab = df[df.order == "AB"].set_index(["source_id", "factor"])
        ba = df[df.order == "BA"].set_index(["source_id", "factor"])
        for r in u.itertuples():
            k = (r.source_id, r.factor)
            row = {"model": model, "source_id": r.source_id, "language": r.language, "factor": r.factor,
                   "file_hash_equal": r.file_hash_equal, "rgb_pixels_equal": r.rgb_pixels_equal,
                   "processor_output_equal": r.processor_output_equal}
            row["display_class"] = ("file_identical" if r.file_hash_equal else
                                    "pixel_identical_only" if r.rgb_pixels_equal else
                                    "processor_identical_only" if r.processor_output_equal else "changed")
            if k not in ab.index or k not in ba.index:
                row.update(category="incomplete")
                pair_rows.append(row)
                continue
            a, b = ab.loc[k], ba.loc[k]
            ca, cb = a[choice_col], b[choice_col]
            ca = ca if ca in ("A", "B") else None
            cb = cb if cb in ("A", "B") else None
            row.update(ab_raw=a.raw_output, ba_raw=b.raw_output, ab_choice=ca, ba_choice=cb,
                       ab_margin=a.effective_margin, ba_margin=b.effective_margin,
                       ab_pixel_sha=a.pixel_values_sha256, ba_pixel_sha=b.pixel_values_sha256)
            if ca is None or cb is None:
                cat = "parse_failure"
                excl.append({"model": model, "source_id": r.source_id, "factor": r.factor,
                             "reason": "invalid_output", "ab_raw": a.raw_output, "ba_raw": b.raw_output})
            elif ca == "A" and cb == "B":
                cat = "baseline_consistent"
            elif ca == "B" and cb == "A":
                cat = "changed_consistent"
            else:
                cat = "order_discordant"
            row["category"] = cat
            row["discordant_letter"] = ca if cat == "order_discordant" else None
            # logit view: order-averaged margin in favour of the baseline display
            if pd.notna(a.effective_margin) and pd.notna(b.effective_margin):
                c = (float(a.effective_margin) - float(b.effective_margin)) / 2
                row["baseline_margin_avg"] = c
                row["logit_choice"] = "baseline" if c > 0 else "changed" if c < 0 else "tie"
            else:
                row["baseline_margin_avg"] = np.nan
                row["logit_choice"] = "missing"
            pair_rows.append(row)
    pl = pd.DataFrame(pair_rows)
    val = pd.DataFrame(val_rows)
    log("\n== call-level validation\n" + val.T.to_string())
    val.to_csv(out / "validation_calls.csv", index=False)
    pl.to_csv(out / "pair_level.csv", index=False)
    pd.DataFrame(excl, columns=["model", "source_id", "factor", "reason", "ab_raw", "ba_raw"]
                 ).to_csv(out / "exclusions.csv", index=False)
    if pl.empty:
        log("no raw data yet")
        return
    log("\n== display classes (source x factor comparisons)\n"
        + pl.groupby(["model", "factor", "display_class"]).size().unstack(fill_value=0).to_string())

    # ---------------- joint cluster bootstrap: one draw of sources per language and replicate
    rng = np.random.default_rng(S.SEED)
    sources = {l: np.array(sorted(units[units.language == l].source_id.unique())) for l in LANGS}
    assert all(len(s) == 100 for s in sources.values())
    W = {l: S.cluster_weights(sources[l], rng, args.reps) for l in LANGS}
    done_models = [m for m in MODELS if m in set(pl.model)]

    summary, tests = [], {}
    for model in done_models:
        for factor in FACTORS:
            for subset in ("all", "changed", "identical"):
                d = pl[(pl.model == model) & (pl.factor == factor)]
                if subset == "changed":
                    d = d[d.display_class == "changed"]
                elif subset == "identical":
                    d = d[d.display_class != "changed"]
                if d.empty:
                    continue
                per_lang, boots = {}, {}
                for l in LANGS + ["all"]:
                    g = d if l == "all" else d[d.language == l]
                    comp = g[g.category != "incomplete"]
                    n = len(comp)
                    counts = {c: int((comp.category == c).sum()) for c in CATS}
                    assert sum(counts.values()) == n
                    acc = counts["baseline_consistent"] + counts["changed_consistent"]
                    row = {"model": model, "factor": factor, "subset": subset, "language": l,
                           "n_units": len(g), "n_completed": n, "n_incomplete": len(g) - n, **counts,
                           **{c + "_pct": 100 * counts[c] / n if n else np.nan for c in CATS},
                           "net_baseline_preference_pp":
                               100 * (counts["baseline_consistent"] - counts["changed_consistent"]) / n
                               if n else np.nan,
                           "acceptance_pct": 100 * acc / n if n else np.nan,
                           "baseline_share_of_accepted_pct":
                               100 * counts["baseline_consistent"] / acc if acc else np.nan,
                           "discordant_A_both": int((comp.discordant_letter == "A").sum()),
                           "discordant_B_both": int((comp.discordant_letter == "B").sum()),
                           "logit_baseline": int((comp.logit_choice == "baseline").sum()),
                           "logit_changed": int((comp.logit_choice == "changed").sum()),
                           "logit_tie": int((comp.logit_choice == "tie").sum()),
                           "logit_missing": int((comp.logit_choice == "missing").sum())}
                    per_lang[l] = row
                    if l != "all" and n:
                        s = comp.set_index("source_id")
                        val_net = np.array([{"baseline_consistent": 1.0, "changed_consistent": -1.0}
                                            .get(s.category.get(x), 0.0) if x in s.index else np.nan
                                            for x in sources[l]])
                        val_acc = np.array([float(s.category.get(x) in ("baseline_consistent",
                                            "changed_consistent")) if x in s.index else np.nan
                                            for x in sources[l]])
                        val_base = np.array([float(s.category.get(x) == "baseline_consistent")
                                             if x in s.index else np.nan for x in sources[l]])
                        net = S.wmean(val_net, W[l])
                        a_ = S.wmean(val_acc, W[l])
                        b_ = S.wmean(val_base, W[l])
                        with np.errstate(invalid="ignore", divide="ignore"):
                            share = np.where(a_ > 0, b_ / a_, np.nan)
                        boots[l] = (net, a_, share)
                        for name, bt in (("net_baseline_preference_pp", net), ("acceptance_pct", a_),
                                         ("baseline_share_of_accepted_pct", share)):
                            lo, hi = S.ci(100 * bt) if np.isfinite(bt).any() else (np.nan, np.nan)
                            row[name + "_ci95_lo"], row[name + "_ci95_hi"] = lo, hi
                # equal-weight language mean (languages that have completed units in the subset)
                have = [l for l in LANGS if l in boots]
                eq = {"model": model, "factor": factor, "subset": subset,
                      "language": "equal_weight_mean", "languages_in_mean": "|".join(have),
                      "n_units": per_lang["all"]["n_units"],
                      "n_completed": per_lang["all"]["n_completed"]}
                for i, name in enumerate(("net_baseline_preference_pp", "acceptance_pct",
                                          "baseline_share_of_accepted_pct")):
                    pts = [per_lang[l][name] for l in have]
                    eq[name] = float(np.nanmean(pts)) if have else np.nan
                    if have:
                        bt = 100 * np.nanmean([boots[l][i] for l in have], axis=0)
                        eq[name + "_ci95_lo"], eq[name + "_ci95_hi"] = S.ci(bt)
                        if i == 0:
                            eq["bootstrap_p"] = S.boot_p(bt)
                            if subset == "changed" and factor != "composite" and len(have) == 3:
                                tests[(model, factor)] = eq["bootstrap_p"]
                summary += [per_lang[l] for l in LANGS + ["all"]] + [eq]
    summ = pd.DataFrame(summary)
    adj = S.holm(tests) if tests else {}
    summ["holm_p"] = [adj.get((r.model, r.factor)) if (r.language == "equal_weight_mean"
                      and r.subset == "changed") else np.nan for r in summ.itertuples()]
    summ.to_csv(out / "summary.csv", index=False)
    log(f"\nHolm family: net baseline preference on the changed subset, six single factors x "
        f"{len(done_models)} models = {len(tests)} tests (composite reported separately)")
    show = summ[(summ.language == "all")][["model", "factor", "subset", "n_completed"] + CATS
                                          + ["net_baseline_preference_pp", "acceptance_pct",
                                             "baseline_share_of_accepted_pct",
                                             "discordant_A_both", "discordant_B_both"]]
    log("\n== pooled counts (language=all)\n" + show.round(2).to_string(index=False))
    eqs = summ[(summ.language == "equal_weight_mean") & (summ.subset == "changed")][
        ["model", "factor", "n_completed", "net_baseline_preference_pp",
         "net_baseline_preference_pp_ci95_lo", "net_baseline_preference_pp_ci95_hi",
         "bootstrap_p", "holm_p"]]
    log("\n== primary: net baseline preference (pp), changed subset, equal-weight language mean\n"
        + eqs.round(4).to_string(index=False))

    # ---------------- replay check against the archived Qwen composite contrast
    if "qwen" in done_models and ARCHIVE.exists():
        arch = pd.DataFrame([json.loads(line) for line in open(ARCHIVE)])
        arch = arch[arch.contrast_type == "visual_only_gold"]
        new = pd.DataFrame([json.loads(line) for line in open(args.raw / "qwen__e5_calls.jsonl")])
        new = new[new.factor == "composite"]
        m = arch.merge(new, left_on=["rq0_id", "order"], right_on=["source_id", "order"],
                       suffixes=("_arch", "_new"), validate="one_to_one")
        q = pl[(pl.model == "qwen") & (pl.factor == "composite")].category.value_counts().to_dict()
        rep = {"calls_compared": len(m),
               "verdict_agreement": int((m.parsed_choice_arch == m[choice_col]).sum()),
               "raw_output_identical": int((m.raw_output_arch == m.raw_output_new).sum()),
               "margin_exact": int((m.margin_arch == m.margin_new).sum()),
               "margin_mean_abs_dev": float((m.margin_arch - m.margin_new).abs().mean()),
               "margin_max_abs_dev": float((m.margin_arch - m.margin_new).abs().max()),
               "archive_counts_baseline/changed/discordant": "168/2/130",
               "new_counts_baseline/changed/discordant/parse_failure":
                   "/".join(str(q.get(c, 0)) for c in CATS)}
        (out / "replay_check_qwen_composite.json").write_text(json.dumps(rep, indent=2) + "\n")
        log("\n== replay check, Qwen composite vs archive (not used to tune anything)\n"
            + json.dumps(rep, indent=2))

    # ---------------- figure data + LaTeX
    fig = summ[summ.subset.isin(["changed", "all"])].copy()
    fig.to_csv(out / "figure_data.csv", index=False)
    (out / "figure_data_README.txt").write_text(
        "figure_data.csv: one row per model x factor x subset x language.\n"
        "Stacked bar: baseline_consistent_pct, changed_consistent_pct, order_discordant_pct,\n"
        "parse_failure_pct (denominator n_completed; they sum to 100).\n"
        "Point + interval: net_baseline_preference_pp = (baseline_consistent - changed_consistent)\n"
        "/ n_completed * 100 with _ci95_lo/_ci95_hi (source-cluster bootstrap, 10,000 reps);\n"
        "positive = baseline display preferred.  subset=changed: displays whose pixels differ after\n"
        "decoding and after the model's own preprocessing (use for preference); subset=all: all 300.\n"
        "language=equal_weight_mean is the mean of the per-language values; language=all pools counts.\n"
        "composite has its own baseline file and must not be plotted on a common baseline axis.\n")
    lines = ["% E5: consistent choices between two displays of the same code (changed-display subset)",
             "\\begin{table}[t]", "\\centering",
             "\\caption{E5. Choices between the baseline display and one changed display of the same "
             "code, on comparisons whose pixels differ ($n$). Counts are pairs; the net preference is "
             "(baseline $-$ changed)/$n$ in percentage points, equal-weight mean over languages, with "
             "95\\% source-cluster bootstrap intervals. The composite row uses a different baseline "
             "file.}", "\\label{tab:e5}", "\\small",
             "\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Model & Changed display & $n$ & Baseline & Changed & Discordant & Invalid & "
             "Net baseline preference (pp) \\\\", "\\midrule"]
    for model in done_models:
        for factor in FACTORS:
            a = summ[(summ.model == model) & (summ.factor == factor) & (summ.subset == "changed")
                     & (summ.language == "all")]
            e = summ[(summ.model == model) & (summ.factor == factor) & (summ.subset == "changed")
                     & (summ.language == "equal_weight_mean")]
            if a.empty:
                continue
            a, e = a.iloc[0], e.iloc[0]
            lines.append(
                f"{NAMES[model]} & {FLABEL[factor]} & {int(a.n_completed)} & {int(a.baseline_consistent)} & "
                f"{int(a.changed_consistent)} & {int(a.order_discordant)} & {int(a.parse_failure)} & "
                f"{e.net_baseline_preference_pp:+.1f} [{e.net_baseline_preference_pp_ci95_lo:+.1f}, "
                f"{e.net_baseline_preference_pp_ci95_hi:+.1f}] \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    (out / "tables.tex").write_text("\n".join(lines) + "\n")
    log("\nANALYSIS_OK " + str(out))


if __name__ == "__main__":
    main()
