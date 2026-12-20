#!/usr/bin/env python3
"""E13 tables and figure data from analysis/estimates.csv (rerun after the E7 grid is complete).
Writes report/tables.tex, report/figure_data.csv, report/key_numbers.csv."""
from pathlib import Path
import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "report"
OUT.mkdir(exist_ok=True)
est = pd.read_csv(RUN / "analysis/estimates.csv")
ORDER = ["opus55", "haiku55", "sol62", "gemma4", "gemma", "qwen3", "internvl3_5", "qwen"]
NAMES = {"opus55": "Claude Opus 5.5", "haiku55": "Claude Haiku 5.5", "sol62": "GPT-6.2 Sol",
         "qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma-4-12B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B",
         "internvl3_5": "InternVL3.5-8B"}
COLS = [("base:S", "S"), ("base:K", "K"), ("base:E", "E"), ("dS_image_minus_source", r"$\Delta S$ img$-$src"),
        ("position_effect", "Position"), ("label_effect", "Label"), ("flip_repeat", "Flip rep."),
        ("flip_blur4", r"Flip $\sigma$4"), ("flip_wrap60", "Flip wrap60"),
        ("excess_flip_blur4", r"Excess $\sigma$4"), ("excess_flip_wrap60", "Excess wrap60")]


def cell(r, ci=True):
    if r is None:
        return "--"
    s = f"{r.estimate:.1f}"
    if ci and pd.notna(r.get("ci95_lo")):
        s += f" [{r.ci95_lo:.1f}, {r.ci95_hi:.1f}]"
    if pd.notna(r.get("holm_p_primary")) and r.holm_p_primary < 0.05:
        s += r"$^{*}$"
    return s


def get(m, e, parser, lang="equal_weight_mean"):
    x = est[(est.model == m) & (est.estimand == e) & (est.parser == parser) & (est.language == lang)]
    return None if x.empty else x.iloc[0]


lines = []
for parser in ("lenient", "strict"):
    cap = ("E13: API models and the five open models on the same 883 pairs (" + parser + " parser"
           + (", primary" if parser == "lenient" else ", format-compliance sensitivity") + "). Percent / percentage points, "
           "equal-weight mean of Java, Python and CUDA; 95\\% snippet-cluster bootstrap intervals. "
           "S = pairs not order-consistent; K = conditional accuracy; E = yield; $\\Delta S$ = image $-$ source; "
           "position/label effects as in E2; flips = fixed-order verdict changes from the base image; "
           "repeat = same request sent again (API) or the same call in two runs (open models, greedy); "
           "excess = flip $-$ repeat flip. $^{*}$ Holm-adjusted $p<0.05$ within model over the five primary tests. "
           "-- = not yet available, and Holm not yet applied (E7 grid of that model still running).")
    lines += [r"\begin{table*}[t]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
              r"\caption{" + cap + "}", r"\label{tab:e13-" + parser + "}",
              r"\begin{tabular}{l" + "r" * len(COLS) + "}", r"\toprule",
              "Model & " + " & ".join(c for _, c in COLS) + r" \\", r"\midrule"]
    for i, m in enumerate(ORDER):
        if i == 3:
            lines.append(r"\midrule")
        row = [NAMES[m]] + [cell(get(m, e, parser), ci=e.startswith(("d", "position", "label", "excess")))
                            for e, _ in COLS]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
(OUT / "tables.tex").write_text("\n".join(lines))

fig = est[est.estimand.isin([e for e, _ in COLS] + ["source:S", "source:E", "source:K"])].copy()
fig["model_name"] = fig.model.map(NAMES)
fig.to_csv(OUT / "figure_data.csv", index=False)
key = est[(est.language == "equal_weight_mean") & est.estimand.isin([e for e, _ in COLS])]
key.pivot_table(index=["parser", "model"], columns="estimand", values="estimate").round(2).to_csv(OUT / "key_numbers.csv")
print((OUT / "tables.tex").read_text()[:3000])
print("E13_TABLES_OK")
