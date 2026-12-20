#!/usr/bin/env python3
"""Paper tables (Markdown + LaTeX) from analysis/*.csv. No new numbers: formatting only.
usage: e7b_tables.py   -> report/tables.md, report/tables.tex
dornfix copy (2026-12-19): usage e7b_tables.py ANALYSIS_DIR OUT_DIR; the pair counts in the caption come from
condition_metrics.csv."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import sys
from pathlib import Path

import pandas as pd

RUN = Path(_REPRO_ROOT + "/E7_rq2_fullgrid_gemma4/runs/20261217_other_models")
A, OUT = Path(sys.argv[1]), Path(sys.argv[2])   # dornfix
ORDER = ["Qwen2.5-VL-7B", "Gemma4-12B", "InternVL3.5-8B", "Gemma-3-12B", "Qwen3-VL-8B"]
COND = ["monokai_dark__fs20__wrap80__lnon", "monokai_dark__fs20__wrap60__lnon", "monokai_dark__fs24__wrap80__lnon",
        "monokai_dark__fs24__wrap60__lnon", "friendly_light__fs20__wrap80__lnon", "friendly_light__fs20__wrap60__lnon",
        "friendly_light__fs24__wrap80__lnon", "friendly_light__fs24__wrap60__lnon", "mono_light__fs20__wrap80__lnon",
        "mono_light__fs20__wrap60__lnon", "mono_light__fs24__wrap80__lnon", "mono_light__fs24__wrap60__lnon",
        "no_indent", "no_blank_lines", "gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"]
LABEL = {"no_indent": "no indentation", "no_blank_lines": "no blank lines", "gaussian_sigma_1": "blur $\\sigma$=1",
         "gaussian_sigma_2": "blur $\\sigma$=2", "gaussian_sigma_4": "blur $\\sigma$=4"}
GROUPS = ["theme", "font_size", "wrap_width", "no_indent", "no_blank_lines", "gaussian_sigma_1", "gaussian_sigma_2",
          "gaussian_sigma_4"]
GLABEL = {"theme": "theme (12 contrasts)", "font_size": "font size (6)", "wrap_width": "wrap width (6)",
          "no_indent": "no indentation", "no_blank_lines": "no blank lines", "gaussian_sigma_1": "blur $\\sigma$=1",
          "gaussian_sigma_2": "blur $\\sigma$=2", "gaussian_sigma_4": "blur $\\sigma$=4"}


def label(c):
    if c in LABEL:
        return LABEL[c]
    t, f, w, _ = c.split("__")
    return f"{t.replace('_', ' ')}, {f[2:]} px, wrap {w[4:]}" + (" (baseline)" if c == COND[0] else "")


def pct(x):
    return f"{100 * x:.1f}"


def main():
    m = pd.read_csv(A / "condition_metrics.csv"); d = pd.read_csv(A / "delta_vs_baseline.csv")
    fl = pd.read_csv(A / "flips_lenient/flips_by_group.csv")
    models = [x for x in ORDER if x in set(m.model)]
    npairs = m[m.language != "equal_weight_mean"].groupby("language").n_pairs.unique()   # dornfix
    assert all(len(v) == 1 for v in npairs)
    npairs = {k: int(v[0]) for k, v in npairs.items()}
    ncap = ("1,000 pairs each" if all(v == 1000 for v in npairs.values()) else
            ", ".join(f"{k} {npairs[k.lower()]:,}" for k in ("Java", "Python", "CUDA")) + " pairs")
    md, tex = [], []
    # Table 1: per condition, equal-weight language mean, strict parser; delta marker from Holm
    e = m[(m.parser == "strict") & (m.language == "equal_weight_mean")].set_index(["model", "condition"])
    dd = d[(d.parser == "strict") & (d.language == "equal_weight_mean")].set_index(["model", "condition", "metric"])

    def cell(mod, c, k):
        v = pct(e.loc[(mod, c), k])
        if c != COND[0] and dd.loc[(mod, c, k), "holm_p"] < 0.05:
            v += "*"
        return v
    md.append("Table A. Per condition, equal-weight mean of the three languages, strict parser (%). "
              "S = order-inconsistent or unparsed pairs, E = correct accepted / all pairs, D = order-averaged logit "
              "accuracy. * = differs from the baseline rendering after Holm (16 conditions, per model and metric).\n")
    md.append("| Condition | " + " | ".join(f"{x} S | {x} E | {x} D" for x in models) + " |")
    md.append("|---|" + "---|" * (3 * len(models)))
    for c in COND:
        md.append(f"| {label(c).replace('$', '').replace(chr(92) + 'sigma', 'σ')} | " +
                  " | ".join(" | ".join(cell(x, c, k) for k in ("S", "E", "D")) for x in models) + " |")
    tex += ["\\begin{table*}[t]", "\\centering", "\\small",
            "\\caption{Full RQ2 rendering grid, equal-weight mean over Java, Python and CUDA (" + ncap + ", both orders, "
            "strict parser). S: share of pairs not accepted (order-inconsistent or unparsed); E: correct accepted pairs / all "
            "pairs; D: order-averaged verdict-token logit accuracy. * differs from the baseline rendering "
            "(Holm over 16 conditions; snippet-cluster bootstrap).}",
            "\\label{tab:rq2-fullgrid}", "\\begin{tabular}{l" + "rrr" * len(models) + "}", "\\toprule",
            " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{x}}}" for x in models) + " \\\\",
            "Condition & " + " & ".join("S & E & D" for _ in models) + " \\\\", "\\midrule"]
    for c in COND:
        tex.append(label(c) + " & " + " & ".join(" & ".join(cell(x, c, k).replace("*", "$^{*}$") for k in ("S", "E", "D"))
                                                 for x in models) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    # Table 2: flips (lenient = archive parser), equal-weight mean with intervals
    f = fl[(fl.language == "equal_weight_mean") & (fl.measure == "fixed_order_flip")].set_index(["model", "group"])
    ref = fl[fl.group == "order_disagreement_within_condition"]
    md.append("\nTable B. Fixed-order flip rate against the compared rendering (%), equal-weight language mean "
              "[95% snippet-cluster bootstrap interval], lenient parser (as the archive).\n")
    md.append("| Change | " + " | ".join(models) + " |"); md.append("|---|" + "---|" * len(models))
    for g in GROUPS:
        md.append(f"| {GLABEL[g].replace('$', '').replace(chr(92) + 'sigma', 'σ')} | " + " | ".join(
            f"{f.loc[(x, g), 'value_pct']:.1f} [{f.loc[(x, g), 'lo']:.1f}, {f.loc[(x, g), 'hi']:.1f}]" for x in models) + " |")
    md.append("| order disagreement within a condition (Java / Python / CUDA) | " + " | ".join(
        " / ".join(f"{ref[(ref.model == x) & (ref.language == l)].value_pct.iloc[0]:.1f}" for l in ("java", "python", "cuda"))
        for x in models) + " |")
    tex += ["\\begin{table}[t]", "\\centering", "\\small",
            "\\caption{Fixed-order decision flips between renderings that differ in one factor (\\%, equal-weight mean of "
            "three languages, 95\\% snippet-cluster bootstrap interval). Reference: share of pairs whose two orders disagree "
            "within one condition.}", "\\label{tab:rq2-flips}", "\\begin{tabular}{l" + "c" * len(models) + "}", "\\toprule",
            "Change & " + " & ".join(models) + " \\\\", "\\midrule"]
    for g in GROUPS:
        tex.append(GLABEL[g] + " & " + " & ".join(
            f"{f.loc[(x, g), 'value_pct']:.1f} [{f.loc[(x, g), 'lo']:.1f}, {f.loc[(x, g), 'hi']:.1f}]" for x in models) + " \\\\")
    tex.append("\\midrule")
    tex.append("Order disagreement (J/P/C) & " + " & ".join(
        "/".join(f"{ref[(ref.model == x) & (ref.language == l)].value_pct.iloc[0]:.1f}" for l in ("java", "python", "cuda"))
        for x in models) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    OUT.mkdir(exist_ok=True)
    (OUT / "tables.md").write_text("\n".join(md) + "\n"); (OUT / "tables.tex").write_text("\n".join(tex))
    print("TABLES_OK", models)


if __name__ == "__main__":
    main()
