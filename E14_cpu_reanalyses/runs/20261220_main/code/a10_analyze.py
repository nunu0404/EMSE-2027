#!/usr/bin/env python3
"""E14 A10 -- what the display manipulation delivers to each judge. Exploratory / post hoc. CPU only, no model call.
Writes analysis/A10/ (marker E14_A10_OK in analysis/A10/validation.log).

1. Renderer facts from original_archive/data/render_metadata/grid_render_metadata.csv: canvas width change 80 -> 60 columns,
   share of snippets that gain continuation rows, share that already soft-wrap at 80 columns (overall, by language,
   for every theme x font cell).
2. Effective glyph size at model input from the processor probe of the 17 grid conditions
   (code/a10_probe_grid.py -> analysis/A10/probe/<judge>.per_image.csv): rendered glyph height / character width
   (metadata) x the processor's y / x scale; also in encoder patches. Check: visual tokens per image from the probe vs
   the image-token runs recorded in the E7 grid calls (baseline condition).
3. Wrap reversals (five-judge grid, labels_dorn_corrected pair set, strict parser primary, lenient alongside).
   Reversal = pair accepted (same snippet in both orders) under both renderings, different snippet chosen;
   rate = reversals / jointly accepted pairs. Contrast sets: the baseline-anchored wrap contrast (Monokai 20 px,
   wrap 80 -> 60) and the six wrap contrasts of the grid pooled (each pair counted once per contrast, as
   e7_flips.py). Added rows of a snippet = continuation rows at 60 minus at 80 columns in the same theme x font
   cell; pair dose = added rows of both snippets summed.
   Subsets: canvas-only (no added rows in either snippet) vs rows added; dose bins of the pair's added rows;
   sensitivity = pairs where neither snippet soft-wraps at 80 columns. Reference: theme reversals (baseline ->
   Friendly / Mono, 20 px, wrap 80) on the same subsets. Direction: among reversed pairs whose snippets gained a
   different number of rows, share whose wrap-60 choice is the snippet with fewer added rows (reference: same share
   among pairs accepted in both renderings without reversal).
   Intervals: E7 snippet-cluster bootstrap (stats.py, seed 20261216, 10,000 replicates, one weight matrix per
   language); because several subsets are small in single languages, rates are pooled over the three languages
   (sum over pairs) instead of the E7 equal-weight language mean; per-language counts are written alongside.
   Difference canvas-only minus rows-added: bootstrap p, Holm over the five judges (per parser x contrast set)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a05_a12_lib as L  # noqa: E402

S = L.S
OUT = L.ANA / "A10"
OUT.mkdir(parents=True, exist_ok=True)
log = L.Log(OUT / "validation.log")
L.env_ok()
META = L.EXP / "original_archive/data/render_metadata/grid_render_metadata.csv"
PMETA = L.EXP / "original_archive/data/render_metadata/perturbation_render_metadata.csv"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)

# ---------------------------------------------------------------- 1. renderer facts
m = pd.read_csv(META)
facts = []
for t in L.THEMES:
    for f in L.FONTS:
        a = m[m.condition == L.cond(t, f, 80)].set_index("rq0_id").sort_index()
        b = m[m.condition == L.cond(t, f, 60)].set_index("rq0_id").loc[a.index]
        add = b.continuation_rows - a.continuation_rows
        for lang in ["all"] + L.LANGS:
            k = np.ones(len(a), bool) if lang == "all" else (a.language == lang).to_numpy()
            dw = (a.image_width - b.image_width)[k]
            facts.append(dict(theme=t, font_px=f, language=lang, n_snippets=int(k.sum()), width_diff_min=int(dw.min()),
                              width_diff_max=int(dw.max()), share_gain_rows=float((add[k] > 0).mean()),
                              share_softwrap_at_80=float((a.continuation_rows[k] > 0).mean()),
                              share_softwrap_at_60=float((b.continuation_rows[k] > 0).mean()),
                              added_rows_median=float(add[k].median()), added_rows_p90=float(np.percentile(add[k], 90)),
                              added_rows_max=int(add[k].max()), any_negative_added=bool((add[k] < 0).any())))
F = pd.DataFrame(facts); F.to_csv(OUT / "render_facts.csv", index=False)
log("== 1. renderer facts (grid_render_metadata.csv) ==")
log(F[F.language == "all"].round(3).to_string(index=False))
log(F[(F.theme == "monokai_dark") & (F.font_px == 20)].round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. effective glyph size (probe)
pm = pd.read_csv(PMETA)
glyph = m[m.condition.isin(L.GRID_CONDS)][["condition", "rq0_id", "glyph_height", "char_width", "image_width", "image_height"]]
base_g = glyph[glyph.condition == L.BASE].set_index("rq0_id")
pert = pm[pm.condition.isin(["no_indent", "no_blank_lines", "gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"])]
pert = pert.assign(glyph_height=base_g.glyph_height.reindex(pert.rq0_id).to_numpy(),
                   char_width=base_g.char_width.reindex(pert.rq0_id).to_numpy())[glyph.columns]
glyph = pd.concat([glyph, pert], ignore_index=True)
assert len(glyph) == 17 * 552
probe_rows, missing = [], []
for key in L.MODELS:
    p = L.ANA / f"A10/probe/{key}.per_image.csv"
    if not p.exists():
        missing.append(key); continue
    q = pd.read_csv(p)
    assert len(q) == 17 * 552, (key, len(q))
    q = q.merge(glyph, on=["condition", "rq0_id"], validate="one_to_one")
    assert (q.width == q.image_width).all() and (q.height == q.image_height).all(), key
    q = q.assign(eff_glyph_h=q.glyph_height * q.scale_y, eff_char_w=q.char_width * q.scale_x)
    q = q.assign(eff_glyph_h_patches=q.eff_glyph_h / q.patch_px, eff_char_w_patches=q.eff_char_w / q.patch_px)
    probe_rows.append(q)
if probe_rows:
    Q = pd.concat(probe_rows, ignore_index=True)
    Q.to_csv(OUT / "effective_glyph_per_image.csv", index=False)
    G = Q.groupby(["model", "condition"]).agg(
        images=("rq0_id", "size"), rendered_glyph_h=("glyph_height", "median"),
        scale_y_median=("scale_y", "median"), scale_y_min=("scale_y", "min"), scale_y_max=("scale_y", "max"),
        eff_glyph_h_median=("eff_glyph_h", "median"), eff_glyph_h_p10=("eff_glyph_h", lambda v: np.percentile(v, 10)),
        eff_glyph_h_p90=("eff_glyph_h", lambda v: np.percentile(v, 90)), eff_glyph_h_min=("eff_glyph_h", "min"),
        eff_char_w_median=("eff_char_w", "median"), eff_glyph_h_patches_median=("eff_glyph_h_patches", "median"),
        visual_tokens_median=("visual_tokens", "median")).reset_index()
    G["model"] = G.model.map(L.NAMES)
    G.to_csv(OUT / "effective_glyph_by_condition.csv", index=False)
    # per-snippet change of the effective glyph height, wrap 80 -> 60 (same theme x font) and baseline -> fs24
    ch = []
    for key, q in Q.groupby("model"):
        piv = q.pivot(index="rq0_id", columns="condition", values="eff_glyph_h")
        for a, b in L.WRAP_PAIRS + [(L.BASE, L.cond("monokai_dark", 24, 80))]:
            r = piv[b] / piv[a]
            ch.append(dict(model=L.NAMES[key], from_condition=a, to_condition=b, median_ratio=r.median(),
                           p10_ratio=np.percentile(r, 10), p90_ratio=np.percentile(r, 90),
                           share_smaller=float((r < 0.999).mean()), share_larger=float((r > 1.001).mean())))
    CH = pd.DataFrame(ch); CH.to_csv(OUT / "effective_glyph_change.csv", index=False)
    log("\n== 2. effective glyph height at model input (px; rendered 15 px at 20 px font, 18 px at 24 px) ==")
    log(G.pivot(index="condition", columns="model", values="eff_glyph_h_median").round(1).to_string())
    log(G.pivot(index="condition", columns="model", values="eff_glyph_h_patches_median").round(2).to_string())
    log(CH.round(3).to_string(index=False))
    # check: probe visual tokens vs image-token runs recorded in the grid calls (baseline condition)
    import orjson
    for key in L.MODELS:
        if key in missing:
            continue
        tok = Q[(Q.model == key) & (Q.condition == L.BASE)].set_index("rq0_id").visual_tokens
        f = L.RAW[key] / f"{key}__c07__{L.BASE}.jsonl"
        same = tot = 0; diffs = {}
        for line in open(f, "rb"):
            r = orjson.loads(line)
            for sid, run in zip((r["snippet_first"], r["snippet_second"]), r["image_token_runs"]):
                tot += 1; dlt = int(run[1]) - int(tok[sid]); same += dlt == 0; diffs[dlt] = diffs.get(dlt, 0) + 1
        log(f"  token check {L.NAMES[key]}: probe visual tokens = recorded image-token run length in {same}/{tot} "
            f"image slots (differences: {dict(sorted(diffs.items())[:6])})")
if missing:
    log(f"\nprobe output missing for {missing}: effective glyph size not computed for these judges")

# ---------------------------------------------------------------- 3. wrap reversals
cr = m.pivot_table(index="rq0_id", columns="condition", values="continuation_rows")
THEME_ANCH = [(L.BASE, L.cond("friendly_light", 20, 80)), (L.BASE, L.cond("mono_light", 20, 80))]
SETS = {"wrap_anchored": [L.WRAP60_ANCHORED], "wrap_pooled6": L.WRAP_PAIRS}
BINS = [(0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 20, "11-20"), (21, 10 ** 6, "21+")]
rows, drows, prow = [], [], []
for key in L.MODELS:
    P = L.load_grid(key, conds=set(L.GRID_CONDS))
    for parser in ("strict", "lenient"):
        T = L.by_cond(L.states(P, parser))
        W = L.grid_weights(T[L.BASE])
        ids = np.concatenate([W[l][0] for l in L.LANGS])
        b0 = T[L.BASE].loc[ids]
        lang = b0.language.to_numpy()
        si, sj = b0.snippet_i.to_numpy(), b0.snippet_j.to_numpy()
        no80 = (cr.loc[si, L.BASE].to_numpy() == 0) & (cr.loc[sj, L.BASE].to_numpy() == 0)

        def unit(contrasts):
            """per pair, summed over contrasts: jointly accepted, reversed, and per-contrast dose / direction parts."""
            n = len(ids); out = []
            for a, b in contrasts:
                A, B = T[a].loc[ids], T[b].loc[ids]
                both = (A.accepted & B.accepted).to_numpy(); rev = both & (A.chosen.to_numpy() != B.chosen.to_numpy())
                if b.endswith("wrap60__lnon") and a.endswith("wrap80__lnon"):
                    ai = cr.loc[si, b].to_numpy() - cr.loc[si, a].to_numpy(); aj = cr.loc[sj, b].to_numpy() - cr.loc[sj, a].to_numpy()
                else:   # theme reference: use the anchored wrap cell's added rows to define the same subsets
                    ai = cr.loc[si, L.WRAP60_ANCHORED[1]].to_numpy() - cr.loc[si, L.BASE].to_numpy()
                    aj = cr.loc[sj, L.WRAP60_ANCHORED[1]].to_numpy() - cr.loc[sj, L.BASE].to_numpy()
                fewer = np.where(ai < aj, si, np.where(aj < ai, sj, None))
                out.append(dict(both=both, rev=rev, ai=ai, aj=aj, dose=ai + aj, fewer=fewer, newchoice=B.chosen.to_numpy(),
                                oldchoice=A.chosen.to_numpy()))
            return out

        wl = [W[l][1] for l in L.LANGS]
        cuts = np.cumsum([0] + [len(W[l][0]) for l in L.LANGS])

        def pooled(num, den):
            pt = num.sum() / den.sum() if den.sum() else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                bn = sum(wl[k] @ num[cuts[k]:cuts[k + 1]] for k in range(3)); bd = sum(wl[k] @ den[cuts[k]:cuts[k + 1]] for k in range(3))
                return pt, bn / bd

        for setname, contrasts in list(SETS.items()) + [("theme_anchored_reference", THEME_ANCH)]:
            U = unit(contrasts)
            masks = {"all": lambda u: np.ones(len(ids), bool), "canvas_only": lambda u: (u["ai"] == 0) & (u["aj"] == 0),
                     "rows_added": lambda u: (u["ai"] > 0) | (u["aj"] > 0)}
            for lo, hi, lab in BINS:
                masks[f"dose_{lab}"] = (lambda lo_, hi_: (lambda u: (u["dose"] >= lo_) & (u["dose"] <= hi_)))(lo, hi)
            boots = {}
            for pop, pm_ in (("all_pairs", np.ones(len(ids), bool)), ("no_softwrap_at_80", no80)):
                for sub, fn in masks.items():
                    num = sum(((u["rev"] & fn(u) & pm_)).astype(float) for u in U)
                    den = sum(((u["both"] & fn(u) & pm_)).astype(float) for u in U)
                    pt, bt = pooled(num, den); lo_, hi_ = S.ci(bt)
                    boots[(pop, sub)] = (pt, bt)
                    r = dict(model=L.NAMES[key], parser=parser, contrast_set=setname, n_contrasts=len(contrasts), population=pop,
                             subset=sub, pair_contrast_units=int(sum((fn(u) & pm_).sum() for u in U)), jointly_accepted=int(den.sum()),
                             reversals=int(num.sum()), rate_pct=100 * pt, lo=100 * lo_, hi=100 * hi_)
                    for k, l in enumerate(L.LANGS):
                        r[f"reversals_{l}"] = int(num[cuts[k]:cuts[k + 1]].sum()); r[f"jointly_accepted_{l}"] = int(den[cuts[k]:cuts[k + 1]].sum())
                    rows.append(r)
                a_, b_ = boots[(pop, "canvas_only")], boots[(pop, "rows_added")]
                bt = a_[1] - b_[1]
                drows.append(dict(model=L.NAMES[key], parser=parser, contrast_set=setname, population=pop,
                                  diff_canvas_only_minus_rows_added_pp=100 * (a_[0] - b_[0]), lo=100 * S.ci(bt)[0],
                                  hi=100 * S.ci(bt)[1], bootstrap_p=S.boot_p(bt)))
            if setname != "theme_anchored_reference":
                for pop, pm_ in (("all_pairs", np.ones(len(ids), bool)), ("no_softwrap_at_80", no80)):
                    numr = sum((u["rev"] & pm_ & (u["fewer"] != None) & (u["newchoice"] == u["fewer"])).astype(float) for u in U)  # noqa: E711
                    denr = sum((u["rev"] & pm_ & (u["fewer"] != None)).astype(float) for u in U)  # noqa: E711
                    nums = sum((u["both"] & ~u["rev"] & pm_ & (u["fewer"] != None) & (u["newchoice"] == u["fewer"])).astype(float) for u in U)  # noqa: E711
                    dens = sum((u["both"] & ~u["rev"] & pm_ & (u["fewer"] != None)).astype(float) for u in U)  # noqa: E711
                    p1, b1 = pooled(numr, denr); p2, b2 = pooled(nums, dens); bd = b1 - b2
                    prow.append(dict(model=L.NAMES[key], parser=parser, contrast_set=setname, population=pop,
                                     reversed_with_unequal_added_rows=int(denr.sum()), reversed_toward_fewer_added=int(numr.sum()),
                                     share_toward_fewer_pct=100 * p1, lo=100 * S.ci(b1)[0], hi=100 * S.ci(b1)[1],
                                     stable_with_unequal_added_rows=int(dens.sum()), stable_choice_is_fewer=int(nums.sum()),
                                     stable_share_fewer_pct=100 * p2, stable_lo=100 * S.ci(b2)[0], stable_hi=100 * S.ci(b2)[1],
                                     diff_pp=100 * (p1 - p2), diff_lo=100 * S.ci(bd)[0], diff_hi=100 * S.ci(bd)[1],
                                     bootstrap_p_vs_50=S.boot_p(b1 - 0.5)))
R, Dd, PR = pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(prow)
Dd["holm_p"] = np.nan
for _, g in Dd.groupby(["parser", "contrast_set", "population"]):
    h = S.holm(dict(zip(g.index, g.bootstrap_p)))
    for i, v in h.items():
        Dd.loc[i, "holm_p"] = v
R.to_csv(OUT / "wrap_reversals_by_subset.csv", index=False)
Dd.to_csv(OUT / "wrap_reversals_canvas_only_vs_rows_added.csv", index=False)
PR.to_csv(OUT / "wrap_reversal_direction.csv", index=False)
log("\n== 3. wrap reversals among jointly accepted pairs (strict; pooled over languages) ==")
for setname in ("wrap_anchored", "wrap_pooled6", "theme_anchored_reference"):
    for pop in ("all_pairs", "no_softwrap_at_80"):
        q = R[(R.parser == "strict") & (R.contrast_set == setname) & (R.population == pop)]
        q = q.assign(txt=q.apply(lambda r: f"{r.reversals}/{r.jointly_accepted} {r.rate_pct:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1))
        log(f"-- {setname}, {pop}")
        log(q.pivot(index="subset", columns="model", values="txt").to_string())
log(Dd[Dd.parser == "strict"].round(4).to_string(index=False))
log("\n== direction: reversed pairs whose wrap-60 choice is the snippet with fewer added rows (strict) ==")
log(PR[PR.parser == "strict"].round(3).to_string(index=False))
log.write("E14_A10_OK" if not missing else "E14_A10_PARTIAL (probe missing)")
