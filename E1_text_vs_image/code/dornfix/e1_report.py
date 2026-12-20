#!/usr/bin/env python3
"""E1 LaTeX tables and the paired-difference figure, from the analysis CSVs.

dornfix copy (2026-12-19): reads and writes results_dornfix_original/ (LABEL_DIR =
labels_dorn_corrected/original) or results_dornfix/ (LABEL_DIR = labels_dorn_corrected)."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.dont_write_bytecode = True
E1 = Path(__file__).resolve().parents[2]
LABEL_DIR = Path(os.environ["LABEL_DIR"]).resolve()
_LBL = E1.parent / "labels_dorn_corrected"
RES = {_LBL / "original": E1 / "results_dornfix_original", _LBL: E1 / "results_dornfix"}[LABEL_DIR]
OUT = RES / "paper"
OUT.mkdir(exist_ok=True)
MODELS = ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]
LABEL = {"qwen": "Qwen2.5-VL-7B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B",
         "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B"}
ARM_NAME = {"archive": "archived image run", "image": "same-environment image re-run"}
ARM_STYLE = {"archive": dict(color="#257de0", marker="o"), "image": dict(color="#f47230", marker="s")}

metrics = pd.read_csv(RES / "metrics_by_model_language.csv")
deltas = pd.read_csv(RES / "paired_deltas_ci.csv")
trans = pd.read_csv(RES / "transitions.csv")


def f1(x):
    return "--" if pd.isna(x) else f"{x:.1f}"


def signed(x):
    return "--" if pd.isna(x) else f"{x:+.1f}"


def table(scope: str, arm: str) -> str | None:
    d = deltas[(deltas.scope == scope) & (deltas.image_arm == arm) & (deltas.language == "equal_weight_mean")]
    m = metrics[(metrics.scope == scope) & (metrics.language == "equal_weight_mean")]
    models = [k for k in MODELS if k in set(d.model_key)]
    if not models:
        return None
    n = int(m.n_pairs.iloc[0])
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{E1: the same judge on the same " + f"{n:,}" + r" pairs with rendered images versus raw source text ("
        + ARM_NAME[arm] + r"). Rej.\ = order-swap rejection rate, Cond.\ = accuracy on accepted pairs, "
        r"Avg.\ = accuracy of the order-averaged logit decision; all in \%. $\Delta$ = image $-$ text in "
        r"percentage points with a 95\% snippet-cluster bootstrap percentile interval "
        r"(10{,}000 replicates). Values are equal-weight means over Java, Python and CUDA.}",
        r"\label{tab:e1-" + scope + "-" + arm + "}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Judge & Metric & Image (\%) & Text (\%) & $\Delta$ (pp) & 95\% CI (pp) \\",
        r"\midrule",
    ]
    for k in models:
        first = True
        for metric, name in (("rejection", "Rej."), ("conditional_accuracy", "Cond."), ("average_accuracy", "Avg.")):
            img = m[(m.model_key == k) & (m.input == arm)][f"{metric}_pct"].iloc[0]
            txt = m[(m.model_key == k) & (m.input == "text")][f"{metric}_pct"].iloc[0]
            r = d[(d.model_key == k) & (d.metric == metric)].iloc[0]
            lines.append(f"{LABEL[k] if first else ''} & {name} & {f1(img)} & {f1(txt)} & "
                         f"${signed(r.image_minus_text_pp)}$ & $[{signed(r.ci95_lo)},\\,{signed(r.ci95_hi)}]$ \\\\")
            first = False
        if k != models[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def transition_table(scope: str, arm: str) -> str | None:
    t = trans[(trans.scope == scope) & (trans.image_arm == arm) & (trans.language == "equal_weight_mean")]
    models = [k for k in MODELS if k in set(t.model_key)]
    if not models:
        return None
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{E1 pair-level transitions between input types (" + ARM_NAME[arm] + r"; \% of pairs, "
        r"equal-weight mean over languages). The five cells sum to 100\%.}",
        r"\label{tab:e1-trans-" + scope + "-" + arm + "}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Rejected in one input} & \multicolumn{2}{c}{Accepted in both} & Rejected \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Judge & image only & text only & winner flips & same winner & in both \\", r"\midrule",
    ]
    for k in models:
        r = t[t.model_key == k].iloc[0]
        lines.append(f"{LABEL[k]} & {r.image_only_reject_pct:.1f} & {r.text_only_reject_pct:.1f} & "
                     f"{r.both_accept_winner_flip_pct:.1f} & {r.both_accept_same_winner_pct:.1f} & {r.both_reject_pct:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def figure(scope: str) -> None:
    d = deltas[(deltas.scope == scope) & (deltas.language == "equal_weight_mean")]
    arms = [a for a in ("archive", "image") if a in set(d.image_arm)]
    models = [k for k in MODELS if k in set(d.model_key)]
    if not models:
        return
    panels = [("rejection", "Rejection rate"), ("conditional_accuracy", "Conditional accuracy"),
              ("average_accuracy", "Average accuracy")]
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3), sharey=True)
    off = {a: (o if len(arms) > 1 else 0.0) for a, o in zip(arms, (0.16, -0.16))}
    for ax, (metric, title) in zip(axes, panels):
        ax.axvline(0, color="#666666", lw=0.8, zorder=1)
        for a in arms:
            sub = d[(d.image_arm == a) & (d.metric == metric)].set_index("model_key")
            ys, xs, lo, hi = [], [], [], []
            for i, k in enumerate(models):
                if k in sub.index:
                    r = sub.loc[k]
                    ys.append(len(models) - 1 - i + off[a]); xs.append(r.image_minus_text_pp)
                    lo.append(r.image_minus_text_pp - r.ci95_lo); hi.append(r.ci95_hi - r.image_minus_text_pp)
            ax.errorbar(xs, ys, xerr=[lo, hi], fmt=ARM_STYLE[a]["marker"], color=ARM_STYLE[a]["color"],
                        ms=4, lw=1.2, capsize=2, mec="white", mew=0.6, zorder=3,
                        label=ARM_NAME[a].capitalize())
        ax.set_title(title, fontsize=7.5, color="#191919")
        ax.set_xlabel("Image − text (pp)", color="#191919")
        ax.grid(axis="x", color="#e6e6e6", lw=0.5, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#999999")
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors="#666666")
        ax.set_ylim(-0.6, len(models) - 0.4)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([LABEL[k] for k in reversed(models)], color="#191919")
    if len(arms) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(OUT / f"fig_e1_image_minus_text_{scope}.pdf")
    fig.savefig(OUT / f"fig_e1_image_minus_text_{scope}.png", dpi=200)
    plt.close(fig)


for scope in ("pilot", "full"):
    if scope not in set(deltas.scope):
        continue
    parts = []
    for arm in ("archive", "image"):
        for fn in (table, transition_table):
            t = fn(scope, arm)
            if t:
                parts.append(t)
    (OUT / f"tables_e1_{scope}.tex").write_text("% Requires booktabs. All rates in %, all contrasts in percentage points.\n\n" + "\n".join(parts))
    figure(scope)
    print("wrote", scope)
