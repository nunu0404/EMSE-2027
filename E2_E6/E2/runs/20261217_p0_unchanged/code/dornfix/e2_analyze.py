#!/usr/bin/env python3
"""E2 analysis: position vs. label preference, image vs. source.

  LABEL_DIR=<dir> e2_analyze.py --suffix _dornfix|_dornfix_original [--raw DIR] [--out DIR]
                                [--parser strict|lenient] [--reps N]

Dorn-Java re-scoring copy (code/dornfix/, see DIFF.txt): the scoring key is read from
$LABEL_DIR/E2_scoring_ONLY.csv; the analysed pair set is the set of pairs in that file (pairs
dropped by the corrected-label rule are removed from every analysis; the call-level validation
still covers all calls of the run).  Outputs go to analysis<suffix>/ and analysis_lenient<suffix>/.

Reads raw/<model>__e2_calls.jsonl; scoring_ONLY.csv is opened here only (after inference)
for the acceptance/accuracy columns.  Writes pair_level.csv, cells.csv, summary.csv,
adoption.csv, exclusions.csv, figure_data.csv, tables.tex, validation.log.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[2]
E2 = RUN.parents[1]
sys.path.insert(0, str(E2.parent / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # original e2_lib.py, unchanged
import stats as S  # noqa: E402
import e2_lib as E  # noqa: E402

MODELS = ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma-4-12B", "qwen3": "Qwen3-VL-8B",
         "gemma": "Gemma-3-12B", "internvl3_5": "InternVL3.5-8B"}
LANGS = ["java", "python", "cuda"]
ROUTES = ["image", "source"]
CELLN = [f"{o}_{l}" for o, l in E.CELLS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RUN / "raw")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--suffix", required=True, choices=["_dornfix", "_dornfix_original"])
    ap.add_argument("--parser", choices=["strict", "lenient"], default="strict")
    ap.add_argument("--reps", type=int, default=S.B)
    args = ap.parse_args()
    label_dir = Path(os.environ["LABEL_DIR"])  # no default: the job sets it
    assert (label_dir.name == "original") == (args.suffix == "_dornfix_original"), (label_dir, args.suffix)
    out = args.out or RUN / (("analysis" if args.parser == "strict" else "analysis_lenient") + args.suffix)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "validation.log", "w")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(msg + "\n")

    jobs = pd.read_csv(E2 / "jobs.csv")
    assert len(jobs) == 7200 and not jobs.duplicated(["pair", "order", "first_label", "route"]).any()
    design = (jobs[(jobs.order == "AB") & (jobs.first_label == "A") & (jobs.route == "image")]
              [["pair", "language", "first", "second"]].rename(columns={"first": "X", "second": "Y"})
              .reset_index(drop=True))
    assert len(design) == 900 and (design.groupby("language").size() == 300).all()
    key = pd.read_csv(label_dir / "E2_scoring_ONLY.csv").rename(columns={"protocol_pair_id": "pair"})
    # inner merge: the analysed pairs are those of the label file (in jobs.csv order)
    design = design.merge(key[["pair", "human_preference", "difficulty"]], on="pair",
                          validate="one_to_one")
    N = len(design)
    assert N == len(key) and not key.pair.duplicated().any()
    assert ((design.human_preference == design.X) | (design.human_preference == design.Y)).all()
    strata = design.groupby(["language", "difficulty"]).size()
    cl = S.snippet_clusters()
    design["cX"] = design.X.map(cl).to_numpy()
    design["cY"] = design.Y.map(cl).to_numpy()
    pidx = {p: i for i, p in enumerate(design.pair)}
    expected_ids = set(jobs.pair + "|" + jobs.order + "|" + jobs.first_label + jobs.second_label
                       + "|" + jobs.route)
    choice_col = "strict_choice" if args.parser == "strict" else "lenient_choice"
    log(f"parser={args.parser}; design {N} pairs, same-group pairs: {(design.cX == design.cY).sum()}")
    log(f"label file {label_dir / 'E2_scoring_ONLY.csv'}: {N} pairs; per language x difficulty "
        + ", ".join(f"{l}/{d}={n}" for (l, d), n in strata.items()))

    data, pair_rows, cell_rows, excl_rows, val_rows = {}, [], [], [], []
    for model in MODELS:
        path = args.raw / f"{model}__e2_calls.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in open(path)]
        df = pd.DataFrame(rows)
        ids = set(df.call_id)
        errp = args.raw / f"{model}__e2_calls.errors.jsonl"
        v = {"model": model, "calls": len(df), "duplicate_calls": int(df.call_id.duplicated().sum()),
             "missing_calls": len(expected_ids - ids), "unexpected_calls": len(ids - expected_ids),
             "error_log_lines": sum(1 for _ in open(errp)) if errp.exists() else 0,
             "retried_calls": int((df.attempts > 1).sum())}
        # the model input must show the labels in the order the job asked for
        want_seq = df.first_label + df.second_label
        v["label_order_mismatch"] = int((df.input_label_sequence != want_seq).sum())
        img = df[df.route == "image"]
        v["image_calls_without_2_image_runs"] = int((img.image_token_runs.map(len) != 2).sum())
        # pixels depend on the code order only, never on the label placement
        g = img.groupby(["pair", "code_order"]).pixel_values_sha256.nunique()
        v["pixel_hash_varies_with_labels"] = int((g != 1).sum())
        g2 = img.groupby("pair").pixel_values_sha256.nunique()
        v["pairs_with_same_pixels_in_both_orders"] = int((g2 < 2).sum())
        # label text precedes its image: label token position < start of the image run
        def label_before_image(r):
            pos = [p[0] for p in r.input_label_token_positions if p]
            runs = r.image_token_runs
            return len(pos) == 2 and len(runs) == 2 and pos[0] < runs[0][0] < pos[1] < runs[1][0]
        # the run-time token search misses a label glued to the preceding text (".Code" is one token for the
        # Qwen tokenizers); such calls are counted separately and checked by code/e2_label_position_audit.py,
        # which rebuilds the input ids on CPU (results in audit/label_position_audit_<model>.csv)
        located = img.input_label_token_positions.map(lambda ps: len(ps) == 2 and all(len(p) > 0 for p in ps))
        v["label_position_not_located_at_run_time"] = int((~located).sum())
        v["label_not_before_its_image_where_located"] = int((~img[located].apply(label_before_image, axis=1)).sum()) if located.any() else 0
        ap = RUN / f"audit/label_position_audit_{model}.csv"
        if ap.exists():
            a = pd.read_csv(ap)
            v["posthoc_audit_calls"] = len(a)
            v["posthoc_audit_input_hash_mismatch"] = int((~a.input_ids_hash_equal).sum())
            v["posthoc_audit_label_not_before_image"] = int((~a.label_text_before_its_image).sum())
        v["strict_invalid_calls"] = int(df.strict_choice.isna().sum())
        v["lenient_invalid_calls"] = int(df.lenient_choice.isna().sum())
        v["reached_max_new_tokens"] = int(df.reached_max_new_tokens.sum())
        valid = df[df.strict_choice.notna()]
        v["argmax_mismatch_on_strict_valid"] = int(
            (valid.effective_argmax_choice != valid.strict_choice).sum())
        v["logit_missing_calls"] = int(df.effective_margin.isna().sum())
        v["logit_tie_calls"] = int((df.effective_margin == 0).sum())
        val_rows.append(v)
        if v["missing_calls"] or v["duplicate_calls"] or v["unexpected_calls"]:
            log(f"!! {model}: incomplete or inconsistent call set, skipped: {v}")
            continue
        if v["label_order_mismatch"] or v["pixel_hash_varies_with_labels"]:
            raise RuntimeError(f"label/image mapping error for {model}: {v}")
        # analysis on the pairs of the label file only (validation above covers all calls)
        df = df[df.pair.isin(pidx)].reset_index(drop=True)
        assert len(df) == 8 * N

        x_first = df["first"].to_numpy() == df.pair.map(design.set_index("pair").X).to_numpy()
        df["x_position"] = np.where(x_first, "XY", "YX")
        df["x_label"] = np.where(x_first, df.first_label, df.second_label)
        df["choice"] = df[choice_col]
        df["x"] = [E.x_from_choice(c, fl, xf) for c, fl, xf in zip(df.choice, df.first_label, x_first)]
        df["chosen_id"] = np.where(df.choice.isna(), None,
                                   np.where(df.choice == df.first_label, df["first"], df["second"]))
        df["chose_first"] = np.where(df.choice.isna(), np.nan, (df.choice == df.first_label) * 1.0)
        df["chose_B"] = np.where(df.choice.isna(), np.nan, (df.choice == "B") * 1.0)
        # logit margin in favour of X (effective logits of the label printed before X minus Y's)
        df["mX"] = np.where(df.x_label == "A", 1.0, -1.0) * df.effective_margin.astype(float)

        arr = {r: np.full((N, 4), np.nan) for r in ROUTES}
        mar = {r: np.full((N, 4), np.nan) for r in ROUTES}
        for r in df.itertuples():
            c = E.CELLS.index((r.x_position, r.x_label))
            arr[r.route][pidx[r.pair], c] = r.x
            mar[r.route][pidx[r.pair], c] = r.mX
        data[model] = (arr, mar)

        for (route, lang, pos, lab), g in df.groupby(["route", "language", "x_position", "x_label"]):
            nv = int(g.choice.notna().sum())
            cell_rows.append({
                "model": model, "route": route, "language": lang, "x_position": pos, "x_label": lab,
                "first_label": lab if pos == "XY" else ("B" if lab == "A" else "A"),
                "n_calls": len(g), "n_valid": nv, "invalid_pct": 100 * (1 - nv / len(g)),
                "first_choice_pct_of_valid": 100 * g.chose_first.mean() if nv else np.nan,
                "B_choice_pct_of_valid": 100 * g.chose_B.mean() if nv else np.nan,
                "X_choice_pct_of_valid": 100 * g.x.mean() if nv else np.nan})
        wide = df.pivot(index="pair", columns=["route", "x_position", "x_label"])
        for p, i in pidx.items():
            row = {"model": model, "pair": p, "language": design.language[i],
                   "difficulty": design.difficulty[i], "X": design.X[i], "Y": design.Y[i],
                   "human_preference": design.human_preference[i]}
            for route in ROUTES:
                for c, name in enumerate(CELLN):
                    o, l = E.CELLS[c]
                    row[f"{route}_{name}_raw"] = wide[("raw_output", route, o, l)][p]
                    row[f"{route}_{name}_choice"] = wide[("choice", route, o, l)][p]
                    row[f"{route}_{name}_chosen_id"] = wide[("chosen_id", route, o, l)][p]
                    row[f"{route}_{name}_x"] = arr[route][i, c]
                    row[f"{route}_{name}_marginX"] = mar[route][i, c]
                row[f"{route}_complete4"] = bool(~np.isnan(arr[route][i]).any())
                row[f"{route}_position_contrast"] = float(arr[route][i] @ E.POS)
                row[f"{route}_label_contrast"] = float(arr[route][i] @ E.LAB)
            row["complete8"] = row["image_complete4"] and row["source_complete4"]
            pair_rows.append(row)
        inv = df[df.choice.isna()]
        for r in inv.itertuples():
            excl_rows.append({"model": model, "pair": r.pair, "route": r.route,
                              "x_position": r.x_position, "x_label": r.x_label,
                              "reason": "invalid_output_max_tokens" if r.reached_max_new_tokens
                              else "invalid_output", "raw_output": r.raw_output})

    val = pd.DataFrame(val_rows)
    log("\n== call-level validation\n" + val.T.to_string())
    val.to_csv(out / "validation_calls.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(out / "pair_level.csv", index=False)
    cells = pd.DataFrame(cell_rows)
    pd.DataFrame(excl_rows, columns=["model", "pair", "route", "x_position", "x_label", "reason",
                                     "raw_output"]).to_csv(out / "exclusions.csv", index=False)

    # ---------------- bootstrap weights: one set per language, shared by everything
    rng = np.random.default_rng(S.SEED)
    lang_idx = {l: np.where(design.language.to_numpy() == l)[0] for l in LANGS}
    W = {l: S.pair_weights(design.cX.to_numpy()[ix], design.cY.to_numpy()[ix], rng, args.reps)
         for l, ix in lang_idx.items()}
    ones = {l: np.ones((1, len(ix))) for l, ix in lang_idx.items()}

    def estimate(values: np.ndarray):
        """values (N,), NaN = not in sample -> per-language and equal-weight point + boot."""
        res = {}
        for l, ix in lang_idx.items():
            res[l] = (S.wmean(values[ix], ones[l])[0], S.wmean(values[ix], W[l]),
                      int((~np.isnan(values[ix])).sum()))
        point = np.mean([res[l][0] for l in LANGS])
        boot = np.mean([res[l][1] for l in LANGS], axis=0)
        res["all"] = (point, boot, sum(res[l][2] for l in LANGS))
        return res

    summary, tests = [], {}

    def add(model, route, metric, values, scale=100.0, sample="", family=None, unit="pp"):
        res = estimate(values)
        for scope, (pt, boot, n) in res.items():
            lo, hi = S.ci(boot * scale) if np.isfinite(boot).any() else (np.nan, np.nan)
            row = {"model": model, "route": route, "metric": metric, "language": scope,
                   "estimate": pt * scale, "ci95_lo": lo, "ci95_hi": hi, "unit": unit,
                   "n_pairs_in_sample": n, "sample": sample}
            if scope == "all" and family:
                row["bootstrap_p"] = S.boot_p(boot)
                tests[(model, metric)] = row["bootstrap_p"]
            summary.append(row)

    adoption = []
    for model, (arr, mar) in data.items():
        complete8 = ~np.isnan(arr["image"]).any(axis=1) & ~np.isnan(arr["source"]).any(axis=1)
        for route in ROUTES:
            x = arr[route]
            add(model, route, "position_effect", E.pair_contrast(x, E.POS),
                sample="pairs with all 4 cells of the route valid")
            add(model, route, "label_effect", E.pair_contrast(x, E.LAB),
                sample="pairs with all 4 cells of the route valid")
            for name, coef in (("position_effect", E.POS), ("label_effect", E.LAB)):
                lo, hi = E.bounds(x, coef)
                add(model, route, name + "_worst_bound", lo, sample=f"all {N} pairs, missing imputed")
                add(model, route, name + "_best_bound", hi, sample=f"all {N} pairs, missing imputed")
            # per-label / per-position components (descriptive)
            add(model, route, "position_effect_X_labelled_A", x[:, 0] - x[:, 2], sample="both cells valid")
            add(model, route, "position_effect_X_labelled_B", x[:, 1] - x[:, 3], sample="both cells valid")
            add(model, route, "label_effect_X_first", x[:, 0] - x[:, 1], sample="both cells valid")
            add(model, route, "label_effect_X_second", x[:, 2] - x[:, 3], sample="both cells valid")
            # interaction of position and label (difference of the two position effects)
            add(model, route, "position_x_label_interaction", (x[:, 0] - x[:, 2]) - (x[:, 1] - x[:, 3]),
                sample="pairs with all 4 cells of the route valid")
        for name, coef in (("position_effect", E.POS), ("label_effect", E.LAB)):
            d = E.pair_contrast(arr["image"], coef) - E.pair_contrast(arr["source"], coef)
            d[~complete8] = np.nan
            add(model, "image_minus_source", name, d, sample="pairs with all 8 cells valid",
                family="primary")
            for route in ROUTES:
                v = E.pair_contrast(arr[route], coef).copy()
                v[~complete8] = np.nan
                add(model, route, name + "_common8", v, sample="pairs with all 8 cells valid")
            lo_i, hi_i = E.bounds(arr["image"], coef)
            lo_s, hi_s = E.bounds(arr["source"], coef)
            add(model, "image_minus_source", name + "_worst_bound", lo_i - hi_s,
                sample=f"all {N} pairs, missing imputed")
            add(model, "image_minus_source", name + "_best_bound", hi_i - lo_s,
                sample=f"all {N} pairs, missing imputed")

        # ---- acceptance with the label placement held fixed, code order swapped
        hp_is_x = (design.human_preference == design.X).to_numpy()
        for route in ROUTES:
            x, m = arr[route], mar[route]
            for placement, (c1, c2) in (("first=A", (0, 3)), ("first=B", (1, 2))):
                a, b = x[:, c1], x[:, c2]
                both = ~np.isnan(a) & ~np.isnan(b)
                accepted = both & (a == b)
                correct = accepted & ((a == 1) == hp_is_x)
                parse_fail = ~both
                discord = both & (a != b)
                ms = (m[:, c1] + m[:, c2]) / 2
                l_missing = np.isnan(ms)
                l_tie = ~l_missing & (ms == 0)
                l_correct = ~l_missing & ~l_tie & ((ms > 0) == hp_is_x)
                tag = f"{placement}"
                for metric, vals, unit in (
                        ("acceptance_V_over_N", accepted * 1.0, "%"),
                        ("accepted_correct_K_over_N", correct * 1.0, "%"),
                        ("order_discordant_over_N", discord * 1.0, "%"),
                        ("invalid_pair_over_N", parse_fail * 1.0, "%"),
                        ("conditional_accuracy_K_over_V", np.where(accepted, correct * 1.0, np.nan), "%"),
                        ("random_completion_K_over_N_plus_half_rejected",
                         correct * 1.0 + (~accepted) * 0.5, "%"),
                        ("logit_average_accuracy_over_N", l_correct * 1.0, "%")):
                    add(model, route, f"{metric}[{tag}]", vals, sample=f"all {N} pairs "
                        "(conditional accuracy: accepted pairs)", unit=unit)
                for l in LANGS + ["all"]:
                    ix = lang_idx[l] if l != "all" else np.arange(N)
                    adoption.append({
                        "model": model, "route": route, "label_placement": placement, "language": l,
                        "N": len(ix), "V_accepted": int(accepted[ix].sum()),
                        "K_accepted_correct": int(correct[ix].sum()),
                        "order_discordant": int(discord[ix].sum()),
                        "invalid_pair": int(parse_fail[ix].sum()),
                        "accepted_X": int((accepted & (a == 1))[ix].sum()),
                        "accepted_Y": int((accepted & (a == 0))[ix].sum()),
                        "logit_correct": int(l_correct[ix].sum()), "logit_tie": int(l_tie[ix].sum()),
                        "logit_missing": int(l_missing[ix].sum())})
                assert (accepted.sum() + discord.sum() + parse_fail.sum()) == N

    summ = pd.DataFrame(summary)
    if tests:
        adj = S.holm(tests)
        summ["holm_p"] = [adj.get((r.model, r.metric)) if (r.route == "image_minus_source"
                          and r.language == "all" and (r.model, r.metric) in adj) else np.nan
                          for r in summ.itertuples()]
        log(f"\nHolm family: image-minus-source of position and label effects, "
            f"{len(tests)} tests ({len(data)} models x 2)")
    summ.to_csv(out / "summary.csv", index=False)
    cells.to_csv(out / "cells.csv", index=False)
    adopt = pd.DataFrame(adoption)
    adopt.to_csv(out / "adoption.csv", index=False)

    # ---------------- complete-case drop-outs
    drops = []
    for model, (arr, _) in data.items():
        c_i = ~np.isnan(arr["image"]).any(axis=1)
        c_s = ~np.isnan(arr["source"]).any(axis=1)
        drops.append({"model": model, "pairs": N, "image_complete4": int(c_i.sum()),
                      "source_complete4": int(c_s.sum()), "complete8": int((c_i & c_s).sum()),
                      "dropped_from_image": int((~c_i).sum()), "dropped_from_source": int((~c_s).sum()),
                      "dropped_from_common8": int((~(c_i & c_s)).sum())})
    drops = pd.DataFrame(drops)
    drops.to_csv(out / "complete_case_dropouts.csv", index=False)
    log("\n== complete-case drop-outs\n" + drops.to_string(index=False))

    main_rows = summ[(summ.language == "all") & summ.metric.isin(["position_effect", "label_effect"])]
    log("\n== position / label effects (pp), equal-weight language mean\n"
        + main_rows.drop(columns=["unit", "language"]).to_string(index=False))
    if len(cells):
        pooled = (cells.groupby(["model", "route", "x_position", "x_label"])
                  .apply(lambda g: pd.Series({
                      "n_valid": g.n_valid.sum(), "invalid_pct": 100 * (1 - g.n_valid.sum() / g.n_calls.sum()),
                      "first_choice_pct": np.average(g.first_choice_pct_of_valid.fillna(0), weights=g.n_valid) if g.n_valid.sum() else np.nan,
                      "B_choice_pct": np.average(g.B_choice_pct_of_valid.fillna(0), weights=g.n_valid) if g.n_valid.sum() else np.nan,
                      "X_choice_pct": np.average(g.X_choice_pct_of_valid.fillna(0), weights=g.n_valid) if g.n_valid.sum() else np.nan}),
                      include_groups=False).reset_index())
        pooled.to_csv(out / "cells_pooled.csv", index=False)
        log("\n== cells pooled over languages (valid calls)\n" + pooled.to_string(index=False))
    log("\n== acceptance with fixed label placement (all languages)\n"
        + adopt[adopt.language == "all"].to_string(index=False))

    # ---------------- figure data and LaTeX
    fig = summ[summ.metric.isin(["position_effect", "label_effect"])].copy()
    fig.to_csv(out / "figure_data.csv", index=False)
    (out / "figure_data_README.txt").write_text(
        "figure_data.csv: one row per model x route x metric x language.\n"
        "x axis: estimate (percentage points) with ci95_lo/ci95_hi (cluster bootstrap, 10,000 reps).\n"
        "position_effect > 0: X chosen more often when shown first; label_effect > 0: X chosen more\n"
        "often when its label is A (negative: label B preferred).\n"
        "route=image/source: denominator = pairs with all 4 cells of that route valid (n_pairs_in_sample).\n"
        "route=image_minus_source: denominator = pairs with all 8 cells valid.\n"
        "language=all is the equal-weight mean of the three languages.\n")

    def cell(model, route, metric):
        r = summ[(summ.model == model) & (summ.route == route) & (summ.metric == metric)
                 & (summ.language == "all")].iloc[0]
        return f"{r.estimate:+.1f} [{r.ci95_lo:+.1f}, {r.ci95_hi:+.1f}]"

    lines = ["% E2: position and label effects (percentage points), 95% cluster-bootstrap intervals",
             "\\begin{table}[t]", "\\centering",
             "\\caption{E2. Position effect (X chosen when shown first minus when shown second) and "
             "label effect (X chosen when labelled A minus when labelled B), in percentage points, "
             "equal-weight mean over three languages, with 95\\% cluster-bootstrap intervals. "
             "Image and source columns use pairs with all four cells of that route valid; the "
             "difference uses pairs with all eight cells valid ($n$).}",
             "\\label{tab:e2}", "\\small", "\\begin{tabular}{llrrrr}", "\\toprule",
             "Model & Effect & Image (pp) & Source (pp) & Image $-$ source (pp) & $n$ \\\\", "\\midrule"]
    for model in data:
        for metric, name in (("position_effect", "Position"), ("label_effect", "Label")):
            n = int(summ[(summ.model == model) & (summ.route == "image_minus_source")
                         & (summ.metric == metric) & (summ.language == "all")].n_pairs_in_sample.iloc[0])
            lines.append(f"{NAMES[model]} & {name} & {cell(model, 'image', metric)} & "
                         f"{cell(model, 'source', metric)} & "
                         f"{cell(model, 'image_minus_source', metric)} & {n} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out / "tables.tex").write_text("\n".join(lines) + "\n")
    log("\nANALYSIS_OK " + str(out))


if __name__ == "__main__":
    main()
