#!/usr/bin/env python3
"""E14 A01: RQ4 rebuilt from the same-runner five-judge E7 grid (20261217_other_models, corrected labels, 2,938 pairs).

Outputs (analysis/A01/):
  transitions_strict.csv, transitions_lenient.csv   3x3 correct/incorrect/deferred transitions per model, for the
      16 contrasts against the baseline rendering (family=anchored) and the 24 one-factor contrasts inside the
      12-cell grid (family=grid_one_factor; theme 12, font size 6, wrap width 6), per language and pooled.
  rq4_condition_metrics_{strict,lenient}.csv        S, cond_acc, E (yield), D per condition (copied from
      analysis_dornfix/condition_metrics.csv, one parser per file).
  rq4_delta_vs_baseline_{strict,lenient}.csv        change against the baseline with Holm p (copied, one parser per file)
  rq4_holm_significant_strict.csv                   rows of the strict delta table with Holm p < 0.05
  rq4_flips_by_group_{lenient,strict}.csv, rq4_flips_vs_theme_{lenient,strict}.csv   copied flip tables
  wrap60_headline.csv                               per model: wrap-60 changed outcomes / net correct (both parsers),
      S/E/D deltas with Holm p (strict)
  archive_agreement.csv                             archived four-judge series vs the new grid: same chosen snippet per
      presentation (e7b_analyze.compare, lenient), per condition x language
  archive_transitions_lenient.csv                   anchored transitions in the archived series (archived parser)
  validation.log
Prints E14_A01_OK at the end."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a01_common as C  # noqa: E402

OUT = C.RUN / "analysis/A01"
SRC = C.E7 / "analysis_dornfix"
CELLS = [f"{a}_to_{b}" for a in C.OUTCOMES for b in C.OUTCOMES]


def transitions(t: dict, model: str, parser: str, rows: list, archived: bool = False):
    contrasts = [("anchored", C.anchored_kind(c), C.BASE, c) for c in C.ANCHORED]
    if not archived:
        contrasts += [("grid_one_factor", g, a, b) for g, a, b in C.GRID_ONE_FACTOR]
    for fam, kind, a, b in contrasts:
        if a not in t or b not in t:
            continue
        A, B = t[a], t[b]
        assert (A.index == B.index).all() and (A.snippet_i == B.snippet_i).all()
        for lang in list(C.LANGS) + ["all"]:
            m = np.ones(len(A), bool) if lang == "all" else (A.language == lang).to_numpy()
            oa, ob = A.outcome.to_numpy()[m], B.outcome.to_numpy()[m]
            r = dict(model=model, parser=parser, family=fam, kind=kind, rubric=C.rubric(kind.split(" ")[0]),
                     cond_from=a, cond_to=b, label=f"{C.short(a)} -> {C.short(b)}", language=lang, n_pairs=int(m.sum()))
            for x in C.OUTCOMES:
                for y in C.OUTCOMES:
                    r[f"{x}_to_{y}"] = int(((oa == x) & (ob == y)).sum())
            r["changed"] = int((oa != ob).sum())
            for x in C.OUTCOMES:
                r[f"{x}_from"] = int((oa == x).sum()); r[f"{x}_to"] = int((ob == x).sum())
                r[f"net_{x}"] = r[f"{x}_to"] - r[f"{x}_from"]
            rows.append(r)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m, flush=True); lines.append(str(m))
    log(f"E14 A01 {datetime.now(timezone.utc).isoformat()}; source {C.E7}; labels {C.os.environ['LABEL_DIR']}")
    g = C.E.gold(); log(f"analysed pairs: {len(g)} ({C.E.n_label()})")
    cm = pd.read_csv(SRC / "condition_metrics.csv")
    trows = {"strict": [], "lenient": []}
    new_lenient = {}
    for key in C.MODELS:
        name = C.NAMES[key]
        log(f"== {name} ({key})")
        calls = C.load_model(key, log, check=True)
        for parser in ("strict", "lenient"):
            P = C.pairs(calls, parser, g)
            if parser == "lenient":
                new_lenient[key] = P
            t = C.by_condition(P)
            transitions(t, name, parser, trows[parser])
            # validation: counts per condition x language equal the source condition_metrics.csv
            ref = cm[(cm.model == name) & (cm.parser == parser) & (cm.language != "equal_weight_mean")]
            bad = 0
            for _, r in ref.iterrows():
                q = t[r.condition]; q = q[q.language == r.language]
                bad += int((q.outcome == "correct").sum() != r.n_correct) + int((q.outcome != "deferred").sum() != r.n_accepted)
            log(f"  {parser}: per condition x language correct/accepted counts vs analysis_dornfix/condition_metrics.csv: "
                f"{len(ref)} rows, mismatches {bad}")
            assert bad == 0
        del calls
    for parser in ("strict", "lenient"):
        T = pd.DataFrame(trows[parser])
        T.to_csv(OUT / f"transitions_{parser}.csv", index=False)
        # 3x3 consistency
        assert (T[CELLS].sum(axis=1) == T.n_pairs).all()
        assert (T.changed == T.n_pairs - T[["correct_to_correct", "incorrect_to_incorrect", "deferred_to_deferred"]].sum(axis=1)).all()

    # ---- copied source tables, one parser per file ----
    dv = pd.read_csv(SRC / "delta_vs_baseline.csv")
    for parser in ("strict", "lenient"):
        cm[cm.parser == parser].assign(condition_label=lambda d: d.condition.map(C.short)).to_csv(
            OUT / f"rq4_condition_metrics_{parser}.csv", index=False)
        dv[dv.parser == parser].assign(condition_label=lambda d: d.condition.map(C.short)).to_csv(
            OUT / f"rq4_delta_vs_baseline_{parser}.csv", index=False)
        for f in ("flips_by_group", "flips_vs_theme"):
            pd.read_csv(SRC / f"flips_{parser}/{f}.csv").assign(parser=parser).to_csv(OUT / f"rq4_{f}_{parser}.csv", index=False)
    hs = dv[(dv.parser == "strict") & (dv.holm_p < 0.05)].assign(condition_label=lambda d: d.condition.map(C.short))
    hs.to_csv(OUT / "rq4_holm_significant_strict.csv", index=False)

    # ---- wrap-60 headline ----
    Ts = {p: pd.DataFrame(trows[p]) for p in trows}
    W60 = C.F.cond("monokai_dark", 20, 60)
    hl = []
    for key in C.MODELS:
        name = C.NAMES[key]; r = dict(model=name)
        for p in ("lenient", "strict"):
            x = Ts[p][(Ts[p].model == name) & (Ts[p].family == "anchored") & (Ts[p].cond_to == W60) & (Ts[p].language == "all")].iloc[0]
            r[f"changed_{p}"] = x.changed; r[f"net_correct_{p}"] = x.net_correct; r[f"net_deferred_{p}"] = x.net_deferred
        for k in ("S", "E", "D"):
            z = dv[(dv.model == name) & (dv.parser == "strict") & (dv.language == "equal_weight_mean") & (dv.metric == k) & (dv.condition == W60)].iloc[0]
            r[f"d{k}_pp"] = z.delta_pp; r[f"d{k}_lo"] = z.lo_pp; r[f"d{k}_hi"] = z.hi_pp; r[f"d{k}_holm_p"] = z.holm_p
        hl.append(r)
    HL = pd.DataFrame(hl); HL.to_csv(OUT / "wrap60_headline.csv", index=False)

    # ---- archived four-judge series: agreement and transitions ----
    log("== archived four-judge series (Qwen2.5 full grid; Gemma-3, InternVL3.5, Gemma4 reduced grid + extensions)")
    rep, arows = [], []
    for key in ("qwen", "gemma", "internvl3_5", "gemma4"):
        ref = C.archive(key, g)
        C.E.compare(C.NAMES[key], "archive", "lenient", new_lenient[key], ref, rep)
        ta = {c: q.set_index("pair_id").sort_index() for c, q in ref.groupby("condition")}
        transitions(ta, C.NAMES[key] + " (archive)", "archived", arows, archived=True)
        log(f"  {C.NAMES[key]}: archived conditions {len(ta)}")
    X = pd.DataFrame(rep); X.to_csv(OUT / "archive_agreement.csv", index=False)
    AT = pd.DataFrame(arows); AT.to_csv(OUT / "archive_transitions_lenient.csv", index=False)
    old = pd.read_csv(SRC / "replication_checks.csv")
    old = old[(old.parser_new == "lenient") & old.reference.str.startswith("archived")]
    chk = X.merge(old, on=["model", "condition", "language"], suffixes=("", "_src"))
    log(f"  agreement rows also in analysis_dornfix/replication_checks.csv (Qwen2.5, Gemma4): {len(chk)}, "
        f"same_chosen_snippet mismatches {int((chk.same_chosen_snippet != chk.same_chosen_snippet_src).sum())}")
    assert len(chk) == len(old) and (chk.same_chosen_snippet == chk.same_chosen_snippet_src).all()

    # ---- log summary ----
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    log("\n-- wrap-60 (monokai/20px/60col vs baseline), pooled 2,938 pairs; S/E/D deltas strict, equal-weight language mean")
    log(HL.round(3).to_string(index=False))
    for p in ("strict", "lenient"):
        T = Ts[p]; a = T[(T.family == "anchored") & (T.language == "all")]
        log(f"\n-- anchored transitions, {p} parser, pooled: changed / net correct / net deferred")
        log(a.pivot(index="label", columns="model", values="changed").to_string())
        log(a.pivot(index="label", columns="model", values="net_correct").to_string())
        log(a.pivot(index="label", columns="model", values="net_deferred").to_string())
    log("\n-- Holm-significant changes against the baseline, strict, equal-weight language mean")
    e = hs[hs.language == "equal_weight_mean"]
    log(e[["model", "metric", "condition_label", "delta_pp", "lo_pp", "hi_pp", "holm_p"]].round(4).to_string(index=False))
    log("\n-- Holm-significant cells per model (strict; any language row incl. mean): " +
        str(hs.groupby("model").size().to_dict()))
    y = X.groupby(["model", "condition"]).agg(same=("same_chosen_snippet", "sum"), n=("presentations", "sum"))
    y["pct"] = 100 * y.same / y.n
    log("\n-- archive agreement (same chosen snippet, lenient, pooled over languages, % per condition): min / median / max")
    log(y.groupby("model").pct.agg(["min", "median", "max", "count"]).round(2).to_string())
    log(f"   overall range {y.pct.min():.2f} - {y.pct.max():.2f}")
    aa = AT[AT.language == "all"].assign(model=lambda d: d.model.str.replace(" (archive)", "", regex=False))
    nn = Ts["lenient"][(Ts["lenient"].family == "anchored") & (Ts["lenient"].language == "all")]
    at = aa.merge(nn, on=["model", "cond_to"], suffixes=("_arch", "_new"))
    log("\n-- anchored transitions, archive vs new grid (lenient): changed and net correct")
    log(at[["model", "label_arch", "changed_arch", "changed_new", "net_correct_arch", "net_correct_new"]].to_string(index=False))
    (OUT / "validation.log").write_text("\n".join(lines) + "\nE14_A01_OK\n")
    print("E14_A01_OK")


if __name__ == "__main__":
    main()
