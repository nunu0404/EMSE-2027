#!/usr/bin/env python3
"""Fixed-order flip rates by kind of rendering change (protocol Addendum 1).
usage: LABEL_DIR=<dir> e7_flips.py --out DIR [--archive] [--e7 name=raw_dir ...] [--parser lenient|strict]
dornfix copy (2026-12-19): only the pairs of $LABEL_DIR/rq2_pairs_3000_seed42.csv are analysed (no label is used);
pair counts come from that file."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import argparse, json, os, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import stats as S
PKG = S.PKG
BASE = "monokai_dark__fs20__wrap80__lnon"
THEMES, FONTS, WRAPS = ("monokai_dark", "friendly_light", "mono_light"), (20, 24), (80, 60)
cond = lambda t, f, w: f"{t}__fs{f}__wrap{w}__lnon"
GRID = [cond(t, f, w) for t in THEMES for f in FONTS for w in WRAPS]
PERT = ["no_indent", "no_blank_lines", "gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"]
GROUPS = {
    "theme": [(cond(a, f, w), cond(b, f, w)) for f in FONTS for w in WRAPS for a, b in itertools.combinations(THEMES, 2)],
    "font_size": [(cond(t, 20, w), cond(t, 24, w)) for t in THEMES for w in WRAPS],
    "wrap_width": [(cond(t, f, 80), cond(t, f, 60)) for t in THEMES for f in FONTS],
    "theme_anchored": [(BASE, cond(t, 20, 80)) for t in THEMES[1:]],
    "font_size_anchored": [(BASE, cond("monokai_dark", 24, 80))],
    "wrap_width_anchored": [(BASE, cond("monokai_dark", 20, 60))],
    **{p: [(BASE, p)] for p in PERT}}
RUBRIC = {"theme": "not mentioned", "font_size": "not mentioned (scale)", "wrap_width": "named (line breaks, density)",
          "no_indent": "named (indentation)", "no_blank_lines": "named (spacing)", "gaussian_sigma_1": "legibility",
          "gaussian_sigma_2": "legibility", "gaussian_sigma_4": "legibility"}
VS_THEME = [("wrap_width", "theme"), ("no_indent", "theme"), ("no_blank_lines", "theme"), ("font_size", "theme")]
VS_THEME_ANCH = [("wrap_width_anchored", "theme_anchored"), ("no_indent", "theme_anchored"),
                 ("no_blank_lines", "theme_anchored"), ("font_size_anchored", "theme_anchored")]
LANGS = ["java", "python", "cuda"]
_LAB = pd.read_csv(Path(os.environ["LABEL_DIR"]) / "rq2_pairs_3000_seed42.csv", usecols=["protocol_pair_id", "language"])  # dornfix
KEEP, NL = set(_LAB.protocol_pair_id), _LAB.language.value_counts().to_dict()
assert len(GROUPS["theme"]) == 12 and len(GROUPS["font_size"]) == 6 and len(GROUPS["wrap_width"]) == 6


def load_archive():
    a = pd.read_csv(PKG / "results/rq2_reliability/full_grid_2models/A_B_PAIR_LEVEL.csv",
                    usecols=["experiment", "condition", "model", "language", "pair_id", "snippet_i", "snippet_j", "selected_ab", "selected_ba"])
    a = a[~((a.experiment == "perturbation") & (a.condition == "baseline"))]
    names = {"Qwen/Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B (archive)", "OpenGVLab/InternVL3-8B": "InternVL3-8B (archive)"}
    return {names[m]: d.drop(columns=["experiment", "model"]) for m, d in a.groupby("model")}


def load_e7(raw_dir, parser):
    rows = []
    for f in sorted(Path(raw_dir).glob("*__c*__*.jsonl")):
        if f.name.endswith(".errors.jsonl"):
            continue
        for line in open(f):
            r = json.loads(line)
            ch = r[f"{parser}_choice"]
            rows.append((r["condition"], r["pair_id"], r["language"], r["order"], r["snippet_first"], r["snippet_second"],
                         r["snippet_first"] if ch == "A" else r["snippet_second"] if ch == "B" else None))
    d = pd.DataFrame(rows, columns=["condition", "pair_id", "language", "order", "first", "second", "sel"])
    assert not d.duplicated(["condition", "pair_id", "order"]).any()
    ab, ba = d[d.order == "AB"], d[d.order == "BA"]
    m = ab.merge(ba, on=["condition", "pair_id", "language"], suffixes=("_ab", "_ba"), validate="one_to_one")
    assert (m.first_ab == m.second_ba).all() and (m.second_ab == m.first_ba).all()
    return m.rename(columns={"first_ab": "snippet_i", "second_ab": "snippet_j"})[
        ["condition", "pair_id", "language", "snippet_i", "snippet_j", "sel_ab", "sel_ba"]].rename(
        columns={"sel_ab": "selected_ab", "sel_ba": "selected_ba"})


def analyse(name, d, clus, rows, crow, log):
    have = set(d.condition.unique())
    complete = {c for c in have if (d.condition == c).sum() == len(KEEP)}
    log(f"{name}: complete conditions {len(complete)}/17" + ("" if len(complete) == 17 else f"; missing {sorted(set(GRID + PERT) - complete)}"))
    boot = {}
    for lang in LANGS:
        dl = d[(d.language == lang) & d.condition.isin(complete)]
        if dl.empty:
            continue
        ids = sorted(dl.pair_id.unique()); assert len(ids) == NL[lang]; n = len(ids)
        t = {c: g.set_index("pair_id").loc[ids] for c, g in dl.groupby("condition")}
        first = next(iter(t.values()))
        W = S.pair_weights(clus[first.snippet_i].to_numpy(), clus[first.snippet_j].to_numpy(), np.random.default_rng(S.SEED))
        sel = {c: (x.selected_ab.to_numpy(dtype=object), x.selected_ba.to_numpy(dtype=object)) for c, x in t.items()}
        ok = lambda v: np.array([isinstance(s, str) and s != "" for s in v])
        # reference: within-condition order disagreement over the grid conditions
        gc = [c for c in GRID if c in sel]
        if len(gc) == 12:
            num = sum((ok(sel[c][0]) & ok(sel[c][1]) & (sel[c][0] != sel[c][1])).astype(float) for c in gc)
            den = np.full(n, 12.0)
            bt = (W @ num) / (W @ den)
            rows.append(dict(model=name, language=lang, group="order_disagreement_within_condition", rubric="reference",
                             n_contrasts=12, measure="share_of_pairs", value_pct=100 * num.sum() / den.sum(),
                             lo=100 * S.ci(bt)[0], hi=100 * S.ci(bt)[1], denominator=int(den.sum())))
        for g, contrasts in GROUPS.items():
            if not all(a in sel and b in sel for a, b in contrasts):
                continue
            fn = np.zeros(n); fd = np.zeros(n); cn = np.zeros(n); cd = np.zeros(n); tn = np.zeros(n)
            for a, b in contrasts:
                for o in (0, 1):
                    both = ok(sel[a][o]) & ok(sel[b][o])
                    fd += both; fn += both & (sel[a][o] != sel[b][o])
                va = ok(sel[a][0]) & ok(sel[a][1]) & (sel[a][0] == sel[a][1])
                vb = ok(sel[b][0]) & ok(sel[b][1]) & (sel[b][0] == sel[b][1])
                cd += va & vb; cn += va & vb & (sel[a][0] != sel[b][0]); tn += va ^ vb
            tot = np.full(n, float(len(contrasts)))
            for meas, num, den in (("fixed_order_flip", fn, fd), ("accepted_in_both_but_different_snippet", cn, cd),
                                   ("accepted_under_exactly_one", tn, tot)):
                with np.errstate(invalid="ignore", divide="ignore"):
                    bt = (W @ num) / (W @ den)
                rows.append(dict(model=name, language=lang, group=g, rubric=RUBRIC.get(g.replace("_anchored", ""), ""),
                                 n_contrasts=len(contrasts), measure=meas, value_pct=100 * num.sum() / den.sum() if den.sum() else np.nan,
                                 lo=100 * S.ci(bt)[0], hi=100 * S.ci(bt)[1], denominator=int(den.sum())))
                boot[(lang, g, meas)] = (num.sum() / den.sum() if den.sum() else np.nan, bt)
    for meas in ("fixed_order_flip", "accepted_in_both_but_different_snippet", "accepted_under_exactly_one"):
        for g in GROUPS:
            if all((l, g, meas) in boot for l in LANGS):
                pt = np.mean([boot[(l, g, meas)][0] for l in LANGS]); bt = np.mean([boot[(l, g, meas)][1] for l in LANGS], axis=0)
                rows.append(dict(model=name, language="equal_weight_mean", group=g, rubric=RUBRIC.get(g.replace("_anchored", ""), ""),
                                 n_contrasts=len(GROUPS[g]), measure=meas, value_pct=100 * pt, lo=100 * S.ci(bt)[0], hi=100 * S.ci(bt)[1],
                                 denominator=""))
    for fam, pairs_ in (("all_cells", VS_THEME), ("anchored", VS_THEME_ANCH)):
        ps = {}
        for a, b in pairs_:
            if not all((l, x, "fixed_order_flip") in boot for l in LANGS for x in (a, b)):
                continue
            pt = np.mean([boot[(l, a, "fixed_order_flip")][0] - boot[(l, b, "fixed_order_flip")][0] for l in LANGS])
            bt = np.mean([boot[(l, a, "fixed_order_flip")][1] - boot[(l, b, "fixed_order_flip")][1] for l in LANGS], axis=0)
            ps[(a, b)] = S.boot_p(bt)
            crow.append(dict(model=name, family=fam, contrast=f"{a} - {b}", diff_pp=100 * pt, lo=100 * S.ci(bt)[0], hi=100 * S.ci(bt)[1],
                             bootstrap_p=ps[(a, b)]))
        h = S.holm(ps)
        for r in crow:
            if r["model"] == name and r["family"] == fam:
                a, b = r["contrast"].split(" - "); r["holm_p"] = h[(a, b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--archive", action="store_true")
    ap.add_argument("--e7", nargs="*", default=[]); ap.add_argument("--parser", default="lenient")
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(m=""):
        print(m, flush=True); lines.append(str(m))
    data = load_archive() if args.archive else {}
    for spec in args.e7:
        n, p = spec.split("=", 1); data[n] = load_e7(p, args.parser)
    data = {n: d[d.pair_id.isin(KEEP)] for n, d in data.items()}   # dornfix: analysed pair set = pairs of the label file
    clus = S.snippet_clusters(); rows, crow = [], []
    for n, d in data.items():
        analyse(n, d, clus, rows, crow, log)
    R = pd.DataFrame(rows); C = pd.DataFrame(crow)
    R.to_csv(args.out / "flips_by_group.csv", index=False); C.to_csv(args.out / "flips_vs_theme.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    e = R[(R.language == "equal_weight_mean")]
    log("\n== equal-weight language mean (%), rows = group, columns = measure")
    for n in data:
        log(f"-- {n}")
        x = e[e.model == n].assign(v=lambda t: t.value_pct.round(1).astype(str) + " [" + t.lo.round(1).astype(str) + ", " + t.hi.round(1).astype(str) + "]")
        log(x.pivot(index="group", columns="measure", values="v").reindex(list(GROUPS)).to_string())
        ref = R[(R.model == n) & (R.group == "order_disagreement_within_condition")]
        log("   order disagreement within condition by language (%): " + str(dict(zip(ref.language, ref.value_pct.round(1)))))
    log("\n== fixed-order flip rate differences against the theme group (pp)"); log(C.round(3).to_string(index=False))
    (args.out / "validation.log").write_text("\n".join(lines) + "\nFLIPS_OK\n"); print("FLIPS_OK")


if __name__ == "__main__":
    main()
