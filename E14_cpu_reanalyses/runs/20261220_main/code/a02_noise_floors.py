#!/usr/bin/env python3
"""E14 A02 -- noise floors (exploratory / post hoc; protocol.md section A02).

Part 1 (five-judge grid, E7 20261217_other_models, 2,938 pairs, corrected-label pair set):
  per contrast and per tier: fixed-order flips, reversals among jointly accepted pairs, review-status changes
  (accepted under exactly one condition) and changed outcomes (3-state outcome chose-i / chose-j / deferred differs),
  with chance-expected disagreement and Cohen's kappa. Tiers: rerun (where available), near-null (sigma=1),
  rubric-irrelevant (theme, type size), rubric-named layout (wrap, no indentation, no blank lines), legibility (sigma=4).
  Flip definitions, groups, bootstrap (snippet-cluster, seed 20261216, 10,000, one weight matrix per language) are
  those of E7 code/dornfix/e7_flips.py; the recomputed flip rates and intervals are checked against
  analysis_dornfix/flips_{strict,lenient}/flips_by_group.csv. The existing flips_vs_theme Holm tests are reused as is.
Part 2: the archived '865' (Gemma4 wrap-60 changed outcomes) restated as excess over the floors.
Part 3 (RQ1, E1 results_dornfix/paired.csv): image-vs-text pair churn ('3,525' = Gemma4, archive image arm, 8,809
  pairs) against the same-display rerun churn (archive image vs same-environment image re-run), theme churn and
  sigma=1 churn on the 2,938 shared pairs (E7 grid), and E1-image vs E7-baseline cross-runner churn; E1 bootstrap
  (seed 20261216, 10,000, one generator over java/python/cuda, chunks of 500, per scope).
usage: a02_noise_floors.py    (prints E14_A02_OK)"""
from __future__ import annotations

import itertools
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a02_lib import (BASE, E1, E7O, LANGS, MODELS, NAMES, RAW_G4_24GB, RAWDIR, ROOT, RUN, S, grid_tables,  # noqa: E402
                     kappa, load_e7_calls, load_g4_archive, load_qwen_archive, outcome3, rq2_labels, to_pairs)

OUT = RUN / "analysis/A02"
OUT.mkdir(parents=True, exist_ok=True)
LOG: list[str] = []


def log(m=""):
    print(m, flush=True); LOG.append(str(m))


# ---- groups exactly as e7_flips.py
THEMES, FONTS, WRAPS = ("monokai_dark", "friendly_light", "mono_light"), (20, 24), (80, 60)
cond = lambda t, f, w: f"{t}__fs{f}__wrap{w}__lnon"  # noqa: E731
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
TIER = {"rerun_48v24GB": "0 rerun (same runner, other GPU slice)",
        "rerun_vs_archive": "0 rerun (other environment, archived run)",
        "gaussian_sigma_1": "1 near-null (sigma=1)",
        "theme": "2 rubric-irrelevant", "theme_anchored": "2 rubric-irrelevant",
        "font_size": "2 rubric-irrelevant", "font_size_anchored": "2 rubric-irrelevant",
        "wrap_width": "3 rubric-named layout", "wrap_width_anchored": "3 rubric-named layout",
        "no_indent": "3 rubric-named layout", "no_blank_lines": "3 rubric-named layout",
        "gaussian_sigma_2": "4 legibility (intermediate, sigma=2)", "gaussian_sigma_4": "4 legibility (sigma=4)"}
MEAS = {"fixed_order_flip": ("fn", "fd"), "accepted_in_both_but_different_snippet": ("cn", "cd"),
        "accepted_under_exactly_one": ("tn", "tot"), "changed_outcome": ("chg", "tot")}
W60 = cond("monokai_dark", 20, 60)


# ---------------------------------------------------------------- per-contrast statistics
def pos_label(t: pd.DataFrame):
    """position chosen per order ('A' = first shown, 'B' = second shown, 'N' = unparsed)."""
    i, j = t.snippet_i.to_numpy(dtype=object), t.snippet_j.to_numpy(dtype=object)
    ab, ba = t.sel_ab.to_numpy(dtype=object), t.sel_ba.to_numpy(dtype=object)
    lab_ab = np.where(ab == i, "A", np.where(ab == j, "B", "N"))
    lab_ba = np.where(ba == j, "A", np.where(ba == i, "B", "N"))
    return lab_ab, lab_ba


def contrast(ta: pd.DataFrame, tb: pd.DataFrame) -> dict:
    """per-pair arrays for one contrast (fixed pair order) + pooled tables for kappa."""
    assert (ta.snippet_i.to_numpy() == tb.snippet_i.to_numpy()).all()
    la, lb = pos_label(ta), pos_label(tb)
    fd = np.zeros(len(ta)); fn = np.zeros(len(ta)); xa, xb = [], []
    for o in (0, 1):
        both = (la[o] != "N") & (lb[o] != "N")
        fd += both; fn += both & (la[o] != lb[o])
        xa.append(la[o][both]); xb.append(lb[o][both])
    oa, ob = outcome3(ta), outcome3(tb)
    acc_a, acc_b = oa != "D", ob != "D"
    cd = acc_a & acc_b; cn = cd & (oa != ob); tn = acc_a ^ acc_b
    return dict(fd=fd, fn=fn, cd=cd.astype(float), cn=cn.astype(float), tn=tn.astype(float),
                chg=(oa != ob).astype(float), tot=np.ones(len(ta)),
                pos=(np.concatenate(xa), np.concatenate(xb)), out=(oa, ob))


def run_group(name, model, parser, contrasts, tabs_by_lang, W, rows_c, rows_g, boot_store, source):
    """contrasts: list of (label, getter) where getter(lang) -> (ta, tb). Accumulates like e7_flips.analyse."""
    acc = {}
    pooled_pos, pooled_out = ([], []), ([], [])
    for lang in LANGS:
        n = len(tabs_by_lang[lang])
        s = {k: np.zeros(n) for k in ("fd", "fn", "cd", "cn", "tn", "chg", "tot")}
        for lab, get in contrasts:
            ta, tb = get(lang)
            c = contrast(ta, tb)
            for k in s:
                s[k] += c[k]
            kp = kappa(c["pos"][0], c["pos"][1], ("A", "B")); ko = kappa(c["out"][0], c["out"][1], ("i", "j", "D"))
            rows_c.append(dict(source=source, model=NAMES[model], parser=parser, group=name, contrast=lab, language=lang,
                               n_pairs=n, fixed_order_presentations=int(c["fd"].sum()), fixed_order_flips=int(c["fn"].sum()),
                               flip_chance_expected=kp[1] * c["fd"].sum(), kappa_position=kp[2],
                               jointly_accepted=int(c["cd"].sum()), reversals=int(c["cn"].sum()),
                               status_changes=int(c["tn"].sum()), changed_outcomes=int(c["chg"].sum()),
                               changed_chance_expected=ko[1] * n, kappa_outcome=ko[2],
                               deferred_a=int((c["out"][0] == "D").sum()), deferred_b=int((c["out"][1] == "D").sum())))
            pooled_pos[0].append(c["pos"][0]); pooled_pos[1].append(c["pos"][1])
            pooled_out[0].append(c["out"][0]); pooled_out[1].append(c["out"][1])
        acc[lang] = s
    res = dict(source=source, model=NAMES[model], parser=parser, group=name, tier=TIER.get(name, ""),
               n_contrasts=len(contrasts))
    for meas, (nk, dk) in MEAS.items():
        pts, bts = [], []
        for lang in LANGS:
            num, den = acc[lang][nk], acc[lang][dk]
            with np.errstate(invalid="ignore", divide="ignore"):
                bts.append((W[lang] @ num) / (W[lang] @ den))
            pts.append(num.sum() / den.sum() if den.sum() else np.nan)
            boot_store[(source, model, parser, name, meas, lang)] = (pts[-1], bts[-1], num / np.where(den > 0, den, np.nan))
        pt, bt = float(np.mean(pts)), np.mean(bts, axis=0)
        lo, hi = S.ci(bt)
        res[f"{meas}_count"] = int(sum(acc[l][nk].sum() for l in LANGS))
        res[f"{meas}_denominator"] = int(sum(acc[l][dk].sum() for l in LANGS))
        res[f"{meas}_pct"], res[f"{meas}_lo"], res[f"{meas}_hi"] = 100 * pt, 100 * lo, 100 * hi
        boot_store[(source, model, parser, name, meas, "equal_weight_mean")] = (pt, bt, None)
    pp = (np.concatenate(pooled_pos[0]), np.concatenate(pooled_pos[1]))
    po = (np.concatenate(pooled_out[0]), np.concatenate(pooled_out[1]))
    kp = kappa(pp[0], pp[1], ("A", "B")); ko = kappa(po[0], po[1], ("i", "j", "D"))
    res.update(flip_chance_expected_pct=100 * kp[1], kappa_position=kp[2],
               changed_per_contrast=res["changed_outcome_count"] / len(contrasts),
               changed_chance_expected_pct=100 * ko[1], kappa_outcome=ko[2])
    rows_g.append(res)
    return acc


# ---------------------------------------------------------------- E1 bootstrap (replicates e1_analyze.bootstrap_weights)
def e1_weights(design: pd.DataFrame, scope_mask: np.ndarray) -> dict:
    rng = np.random.default_rng(S.SEED)
    out = {}
    for lang in LANGS:
        dl = design[scope_mask & (design.language == lang).to_numpy()]
        clusters = np.unique(np.concatenate([dl.cluster_i, dl.cluster_j]))
        index = {c: k for k, c in enumerate(clusters)}
        gi = dl.cluster_i.map(index).to_numpy(); gj = dl.cluster_j.map(index).to_numpy()
        G = len(clusters); parts = []
        for start in range(0, S.B, 500):
            n = min(500, S.B - start)
            counts = rng.multinomial(G, np.full(G, 1.0 / G), size=n).astype(np.float32)
            parts.append((counts[:, gi] * counts[:, gj]).astype(np.float64))
        out[lang] = np.concatenate(parts)
    return out


def e1_arm(p: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """E1 paired.csv arm -> pair table in the grid format (sel_ab / sel_ba = chosen snippet or None)."""
    na = lambda s: s.where(s.notna(), None).astype(object)  # noqa: E731
    return pd.DataFrame(dict(pair_id=p.protocol_pair_id.to_numpy(), language=p.language.to_numpy(),
                             snippet_i=p.snippet_i.to_numpy(), snippet_j=p.snippet_j.to_numpy(),
                             sel_ab=na(p[f"{prefix}_choice_AB"]).to_numpy(), sel_ba=na(p[f"{prefix}_choice_BA"]).to_numpy()))


def main():
    log(f"E14 A02 noise floors {datetime.now(timezone.utc).isoformat()}")
    lab = rq2_labels()
    ids = {l: sorted(lab[lab.language == l].protocol_pair_id) for l in LANGS}
    keep = pd.Index(sorted(lab.protocol_pair_id))
    log(f"RQ2 pair set: {len(keep)} pairs {dict((l, len(ids[l])) for l in LANGS)}")
    clus = S.snippet_clusters()
    si = lab.set_index("protocol_pair_id")
    W = {l: S.pair_weights(clus[si.loc[ids[l], "snippet_i"]].to_numpy(), clus[si.loc[ids[l], "snippet_j"]].to_numpy(),
                           np.random.default_rng(S.SEED)) for l in LANGS}

    # ---- load all grid runs
    calls = {m: load_e7_calls(RAWDIR[m], m) for m in MODELS}
    log("loaded grid raw calls: " + ", ".join(f"{m} {len(d)}" for m, d in calls.items()))
    c24 = load_e7_calls(RAW_G4_24GB, "gemma4"); log(f"loaded Gemma4 24 GB grid: {len(c24)} calls")
    g4a = load_g4_archive(); log(f"loaded archived Gemma4 reduced grid + extensions: {len(g4a)} calls, conditions "
                                 f"{sorted(g4a.condition.unique())}")
    qa = load_qwen_archive(); log(f"loaded archived Qwen2.5 full grid: {len(qa)} pair rows")

    def by_lang(tabs):
        return {l: {c: t.loc[ids[l]] for c, t in tabs.items()} for l in LANGS}

    rows_c, rows_g, boot, tabs_all = [], [], {}, {}
    for parser in ("strict", "lenient"):
        for m in MODELS:
            T = by_lang(grid_tables(to_pairs(calls[m], parser), keep))
            tabs_all[(m, parser)] = T
            for g, cs in GROUPS.items():
                run_group(g, m, parser, [(f"{a} | {b}", (lambda l, a=a, b=b, T=T: (T[l][a], T[l][b]))) for a, b in cs],
                          {l: T[l][BASE] for l in LANGS}, W, rows_c, rows_g, boot, "grid")
        # rerun floors
        T48 = tabs_all[("gemma4", parser)]
        T24 = by_lang(grid_tables(to_pairs(c24, parser), keep)); tabs_all[("gemma4_24GB", parser)] = T24
        conds = sorted(T48["java"])
        run_group("rerun_48v24GB", "gemma4", parser,
                  [(f"{c} 48GB | {c} 24GB", (lambda l, c=c: (T48[l][c], T24[l][c]))) for c in conds],
                  {l: T48[l][BASE] for l in LANGS}, W, rows_c, rows_g, boot, "grid")
        TA = by_lang(grid_tables(to_pairs(g4a, "lenient"), keep)); tabs_all[("gemma4_archive", "lenient")] = TA
        ca = sorted(TA["java"])
        run_group("rerun_vs_archive", "gemma4", parser,
                  [(f"{c} grid | {c} archive", (lambda l, c=c: (T48[l][c], TA[l][c]))) for c in ca],
                  {l: T48[l][BASE] for l in LANGS}, W, rows_c, rows_g, boot, "grid")
        TQ = by_lang(grid_tables(qa, keep)); tabs_all[("qwen_archive", "archive")] = TQ
        Tq = tabs_all[("qwen", parser)]
        run_group("rerun_vs_archive", "qwen", parser,
                  [(f"{c} grid | {c} archive", (lambda l, c=c: (Tq[l][c], TQ[l][c]))) for c in sorted(TQ["java"])],
                  {l: Tq[l][BASE] for l in LANGS}, W, rows_c, rows_g, boot, "grid")
    # archived Gemma4 grid itself (the source of '865'): groups that are available there
    for g, cs in GROUPS.items():
        if all(a in TA["java"] and b in TA["java"] for a, b in cs):
            run_group(g, "gemma4", "archive_parser", [(f"{a} | {b}", (lambda l, a=a, b=b: (TA[l][a], TA[l][b]))) for a, b in cs],
                      {l: TA[l][BASE] for l in LANGS}, W, rows_c, rows_g, boot, "archived_gemma4_grid")
    T48l = tabs_all[("gemma4", "lenient")]
    run_group("rerun_vs_archive", "gemma4", "archive_parser",
              [(f"{c} archive | {c} grid lenient", (lambda l, c=c: (TA[l][c], T48l[l][c]))) for c in ca],
              {l: TA[l][BASE] for l in LANGS}, W, rows_c, rows_g, boot, "archived_gemma4_grid")
    C, G = pd.DataFrame(rows_c), pd.DataFrame(rows_g)
    C.to_csv(OUT / "contrast_counts.csv", index=False)

    # ---- check against the existing flips_by_group.csv (point and interval)
    log("\n== check: recomputed flip rates vs E7 analysis_dornfix/flips_*/flips_by_group.csv")
    maxdev = 0.0; ncmp = 0
    for parser in ("strict", "lenient"):
        ex = pd.read_csv(E7O / f"analysis_dornfix/flips_{parser}/flips_by_group.csv")
        for r in ex.itertuples():
            if r.group == "order_disagreement_within_condition":
                continue
            key = next(k for k in MODELS if NAMES[k] == r.model)
            pt, bt, _ = boot[("grid", key, parser, r.group, r.measure, r.language)]
            lo, hi = S.ci(bt)
            for a, b in ((100 * pt, r.value_pct), (100 * lo, r.lo), (100 * hi, r.hi)):
                maxdev = max(maxdev, abs(a - b)); ncmp += 1
    log(f"  {ncmp} values compared (value, lo, hi), max abs deviation {maxdev:.3g} pp")
    assert maxdev < 1e-9, "flip recomputation differs from the existing analysis"

    # ---- tier table
    keepcols = ["source", "model", "parser", "tier", "group", "n_contrasts"]
    for meas in MEAS:
        keepcols += [f"{meas}_count", f"{meas}_denominator", f"{meas}_pct", f"{meas}_lo", f"{meas}_hi"]
    keepcols += ["flip_chance_expected_pct", "kappa_position", "changed_per_contrast", "changed_chance_expected_pct",
                 "kappa_outcome"]
    order = ["rerun_48v24GB", "rerun_vs_archive", "gaussian_sigma_1", "theme", "theme_anchored", "font_size",
             "font_size_anchored", "wrap_width", "wrap_width_anchored", "no_indent", "no_blank_lines",
             "gaussian_sigma_2", "gaussian_sigma_4"]
    G["_o"] = G.group.map({g: k for k, g in enumerate(order)})
    G["_m"] = G.model.map({NAMES[m]: k for k, m in enumerate(MODELS)})
    tier = G.sort_values(["source", "parser", "_m", "_o"])[keepcols]
    tier.to_csv(OUT / "tier_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    for parser in ("strict", "lenient"):
        x = tier[(tier.source == "grid") & (tier.parser == parser)]
        log(f"\n== tier table, {parser} parser (equal-weight language mean %, changed outcomes per contrast)")
        log(x[["model", "group", "n_contrasts", "fixed_order_flip_pct", "flip_chance_expected_pct", "kappa_position",
               "accepted_in_both_but_different_snippet_pct", "accepted_under_exactly_one_pct", "changed_outcome_pct",
               "changed_per_contrast", "kappa_outcome"]].round(3).to_string(index=False))

    # ---- existing flips_vs_theme Holm tests (reused, not recomputed)
    vs = []
    for parser in ("strict", "lenient"):
        v = pd.read_csv(E7O / f"analysis_dornfix/flips_{parser}/flips_vs_theme.csv"); v.insert(1, "parser", parser)
        vs.append(v)
    vs = pd.concat(vs); vs.to_csv(OUT / "vs_theme_holm_existing.csv", index=False)
    w = vs[(vs.family == "all_cells") & (vs.contrast == "wrap_width - theme")]
    log("\n== existing Holm tests, wrap width - theme (all cells): "
        + "; ".join(f"{r.model} {r.parser} {r.diff_pp:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] Holm p {r.holm_p:.4f}" for r in w.itertuples()))

    # ---- Part 2: '865' and its grid successors as excess over floors (changed outcomes, wrap-60 anchored)
    log("\n== Part 2: wrap-60 anchored changed outcomes (baseline vs monokai_dark fs20 wrap60) as excess over floors")
    ex_rows = []
    floors = {"theme_anchored": "theme_anchored", "gaussian_sigma_1": "gaussian_sigma_1", "font_size_anchored": "font_size_anchored",
              "rerun_48v24GB": "rerun_48v24GB", "rerun_vs_archive": "rerun_vs_archive"}
    for (src, m, parser, g, meas, lang), (pt, bt, vec) in list(boot.items()):
        if g != "wrap_width_anchored" or meas != "changed_outcome" or lang != "equal_weight_mean":
            continue
        n = len(keep)
        cnt = int(G[(G.source == src) & (G.model == NAMES[m]) & (G.parser == parser) & (G.group == g)].changed_outcome_count.iloc[0])
        for fl in floors:
            k = (src, m, parser, fl, meas, "equal_weight_mean")
            if k not in boot:
                continue
            fr = G[(G.source == src) & (G.model == NAMES[m]) & (G.parser == parser) & (G.group == fl)].iloc[0]
            fcnt = fr.changed_per_contrast
            # paired bootstrap of the difference of equal-weight rates (per pair: wrap-60 change minus mean floor change)
            dbt = bt - boot[k][1]
            lo, hi = S.ci(dbt)
            ex_rows.append(dict(source=src, model=NAMES[m], parser=parser, wrap60_changed=cnt, n_pairs=n, floor=fl,
                                floor_contrasts=int(fr.n_contrasts), floor_changed_per_contrast=fcnt,
                                excess_count=cnt - fcnt, wrap60_changed_pct=100 * pt, floor_changed_pct=100 * boot[k][0],
                                excess_pp=100 * (pt - boot[k][0]), excess_lo=100 * lo, excess_hi=100 * hi,
                                bootstrap_p=S.boot_p(dbt)))
    E = pd.DataFrame(ex_rows)
    E["_m"] = E.model.map({NAMES[m]: k for k, m in enumerate(MODELS)})
    E = E.sort_values(["source", "parser", "_m", "floor"]).drop(columns="_m")
    E.to_csv(OUT / "wrap60_changed_excess_over_floors.csv", index=False)
    log(E.round(2).to_string(index=False))
    a865 = E[(E.source == "archived_gemma4_grid")].wrap60_changed.unique()
    log(f"  archived Gemma4 wrap-60 changed outcomes on 2,938 pairs: {a865} (protocol: 865)")

    # ---- Part 3: RQ1 (E1)
    log("\n== Part 3: RQ1 image-vs-text pair churn against floors (E1 results_dornfix/paired.csv)")
    P = pd.read_csv(E1 / "results_dornfix/paired.csv", low_memory=False)
    rq1, rq1x = [], []
    for scope in ("full", "pilot"):
        for m in MODELS:
            pm = P[P.model_key == m].reset_index(drop=True)
            if scope == "pilot":
                pm = pm[pm.pilot.astype(bool)].reset_index(drop=True)
            design = pm[["protocol_pair_id", "language", "cluster_i", "cluster_j"]]
            We = e1_weights(design, np.ones(len(pm), bool))
            arms = {a: e1_arm(pm, a) for a in ("text", "image_archive", "image_rerun")}
            cmp = {"image_archive vs text": ("image_archive", "text"), "image_rerun vs text": ("image_rerun", "text"),
                   "FLOOR rerun, other environment: archived image arm vs same-environment image re-run": ("image_archive", "image_rerun")}
            pairsets = {k: (arms[a], arms[b]) for k, (a, b) in cmp.items()}
            if scope == "pilot":
                # E7 grid tables on the same pairs (mapping through pair_id; orientation checked)
                labs = rq2_labels().set_index("pair_id")
                r1 = pd.read_csv(ROOT / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv", usecols=["protocol_pair_id", "pair_id"])
                m1 = r1.set_index("protocol_pair_id").loc[pm.protocol_pair_id, "pair_id"]
                rq2id = labs.loc[m1.to_numpy(), "protocol_pair_id"].to_numpy()
                for parser in ("strict", "lenient"):
                    Tg = {c: pd.concat([tabs_all[(m, parser)][l][c] for l in LANGS]).loc[rq2id].reset_index()
                          for c in tabs_all[(m, parser)]["java"]}
                    for c in Tg:
                        assert (Tg[c].snippet_i.to_numpy() == pm.snippet_i.to_numpy()).all()
                    ta = [(f"FLOOR theme anchored (E7 {parser}): {a} vs {b}", Tg[a], Tg[b]) for a, b in GROUPS["theme_anchored"]]
                    tall = [(f"FLOOR theme all cells (E7 {parser})", Tg[a], Tg[b]) for a, b in GROUPS["theme"]]
                    pairsets[f"FLOOR theme anchored (E7 grid, {parser}, mean of 2)"] = [(x[1], x[2]) for x in ta]
                    pairsets[f"FLOOR theme all cells (E7 grid, {parser}, mean of 12)"] = [(x[1], x[2]) for x in tall]
                    pairsets[f"FLOOR sigma=1 vs baseline (E7 grid, {parser})"] = [(Tg[BASE], Tg["gaussian_sigma_1"])]
                    pairsets[f"FLOOR rerun, same environment: E1 image re-run vs E7 grid baseline ({parser})"] = [(arms["image_rerun"], Tg[BASE])]
                    pairsets[f"FLOOR rerun, other environment: E1 archived image arm vs E7 grid baseline ({parser})"] = [(arms["image_archive"], Tg[BASE])]
                    pairsets[f"wrap-60 vs baseline (E7 grid, {parser})"] = [(Tg[BASE], Tg[W60])]
            vecs = {}
            for name, ps in pairsets.items():
                ps = ps if isinstance(ps, list) else [ps]
                n = len(pm); chg = np.zeros(n); fn = np.zeros(n); fd = np.zeros(n); cn = np.zeros(n); cd = np.zeros(n); tn = np.zeros(n)
                xo, yo = [], []
                for ta_, tb_ in ps:
                    ta_ = ta_.reset_index(drop=True); tb_ = tb_.reset_index(drop=True)
                    c = contrast(ta_, tb_)
                    chg += c["chg"]; fn += c["fn"]; fd += c["fd"]; cn += c["cn"]; cd += c["cd"]; tn += c["tn"]
                    xo.append(c["out"][0]); yo.append(c["out"][1])
                k3 = kappa(np.concatenate(xo), np.concatenate(yo), ("i", "j", "D"))
                nc = len(ps); vecs[name] = chg / nc
                lm = pm.language.to_numpy()
                pts, bts = [], []
                for l in LANGS:
                    ix = lm == l
                    pts.append(vecs[name][ix].mean()); bts.append(We[l] @ vecs[name][ix] / We[l].sum(1))
                lo, hi = S.ci(np.mean(bts, axis=0))
                rq1.append(dict(scope=scope, model=NAMES[m], comparison=name, n_contrasts=nc, n_pairs=n,
                                changed_per_contrast=chg.sum() / nc, changed_pct_equal_weight=100 * np.mean(pts),
                                lo=100 * lo, hi=100 * hi, changed_pct_pooled=100 * chg.sum() / (nc * n),
                                status_changes_per_contrast=tn.sum() / nc, reversals_per_contrast=cn.sum() / nc,
                                jointly_accepted_per_contrast=cd.sum() / nc,
                                fixed_order_flip_pct_pooled=100 * fn.sum() / fd.sum() if fd.sum() else np.nan,
                                changed_chance_expected_pct=100 * k3[1], kappa_outcome=k3[2]))
            for name in vecs:
                if not name.startswith("FLOOR"):
                    continue
                for obs in ("image_archive vs text", "image_rerun vs text"):
                    d = vecs[obs] - vecs[name]
                    lm = pm.language.to_numpy()
                    pts = [d[lm == l].mean() for l in LANGS]
                    bt = np.mean([We[l] @ d[lm == l] / We[l].sum(1) for l in LANGS], axis=0)
                    lo, hi = S.ci(bt)
                    rq1x.append(dict(scope=scope, model=NAMES[m], observed=obs, floor=name, n_pairs=len(pm),
                                     observed_changed=vecs[obs].sum(), floor_changed=vecs[name].sum(),
                                     excess_count=vecs[obs].sum() - vecs[name].sum(),
                                     excess_pp_equal_weight=100 * np.mean(pts), lo=100 * lo, hi=100 * hi,
                                     bootstrap_p=S.boot_p(bt)))
    R1, R1x = pd.DataFrame(rq1), pd.DataFrame(rq1x)
    # full-scope restatement: floors measured on the 2,938 shared pairs are extrapolated to 8,809 pairs by their pooled rate
    fs = []
    for m in MODELS:
        nm = NAMES[m]
        full = R1[(R1.scope == "full") & (R1.model == nm)].set_index("comparison")
        pil = R1[(R1.scope == "pilot") & (R1.model == nm)].set_index("comparison")
        obs = full.loc["image_archive vs text"]
        for fl, src in [(k, "full") for k in full.index if k.startswith("FLOOR")] + [(k, "pilot") for k in pil.index if k.startswith("FLOOR")]:
            r = (full if src == "full" else pil).loc[fl]
            fcount = r.changed_per_contrast if src == "full" else r.changed_pct_pooled / 100 * obs.n_pairs
            fs.append(dict(model=nm, observed="image_archive vs text (full scope)", observed_changed=obs.changed_per_contrast,
                           n_pairs=obs.n_pairs, floor=fl, floor_measured_on=("8,809 pairs (direct)" if src == "full"
                                                                             else "2,938 shared pairs, pooled rate x 8,809"),
                           floor_changed=fcount, excess_count=obs.changed_per_contrast - fcount,
                           excess_share_of_observed=1 - fcount / obs.changed_per_contrast))
    FS = pd.DataFrame(fs); FS.to_csv(OUT / "rq1_full_scope_restatement.csv", index=False)
    log("\n-- full-scope restatement of image-vs-text changed pairs (archive arm) as excess over floors")
    log(FS[~FS.floor.str.contains("lenient")].round(1).to_string(index=False))
    R1.to_csv(OUT / "rq1_churn_vs_floors.csv", index=False); R1x.to_csv(OUT / "rq1_excess_over_floors.csv", index=False)
    log(R1[["scope", "model", "comparison", "changed_per_contrast", "changed_pct_equal_weight", "lo", "hi",
            "changed_chance_expected_pct", "kappa_outcome"]].round(2).to_string(index=False))
    g = R1[(R1.scope == "full") & (R1.model == NAMES["gemma4"]) & (R1.comparison == "image_archive vs text")].changed_per_contrast.iloc[0]
    log(f"  Gemma4 image (archive arm) vs text changed pairs, 8,809 pairs: {g:.0f} (protocol: 3,525)")
    log("\n-- excess over floors (observed minus floor; count and equal-weight pp with E1 bootstrap)")
    log(R1x.round(2).to_string(index=False))

    # check transitions.csv: recomputed changed share per language equals image_only + text_only + winner_flip
    tr = pd.read_csv(E1 / "results_dornfix/transitions.csv")
    mx = 0.0
    for r in tr[tr.language == "equal_weight_mean"].itertuples():
        arm = "image_archive vs text" if r.image_arm == "archive" else "image_rerun vs text"
        v = r.image_only_reject_pct + r.text_only_reject_pct + r.both_accept_winner_flip_pct
        mine = R1[(R1.scope == r.scope) & (R1.model == NAMES[r.model_key]) & (R1.comparison == arm)].changed_pct_equal_weight.iloc[0]
        mx = max(mx, abs(mine - v))
    log(f"\n  check vs E1 transitions.csv (changed = image-only + text-only reject + winner flip), max abs dev {mx:.2e} pp")
    assert mx < 1e-3

    # replay audit (30 pairs, 60 calls; same display, same environment) as a call-level reference
    ra = pd.read_csv(E1 / "results/replay_audit.csv")
    ra.to_csv(OUT / "rq1_replay_audit_reference.csv", index=False)
    log("\n-- E1 replay audit (60 calls per judge; archived image calls replayed): verdict identical "
        + ", ".join(f"{r.model_key} {r.verdict_identical}/{r.calls}" for r in ra.itertuples()))

    # legibility context: transcription F1 by sigma (E9 / E9X, same snippets)
    e9 = pd.concat([pd.read_csv(ROOT / "E9_self_legibility/runs/20261218_main/analysis_dornfix/transcript_summary.csv"),
                    pd.read_csv(ROOT / "E9_self_legibility/runs/20261219_internvl3_5/analysis_dornfix/transcript_summary.csv")])
    e9 = e9[e9.metric == "token_f1"]
    e9.to_csv(OUT / "legibility_context_token_f1.csv", index=False)
    log("\n-- transcription token F1 by sigma (context for the near-null tier): "
        + "; ".join(f"{r.model} s{r.sigma_px} {r.mean:.3f}" for r in e9.itertuples()))
    (OUT / "validation.log").write_text("\n".join(LOG) + "\nE14_A02_OK\n")
    print("E14_A02_OK")


if __name__ == "__main__":
    main()
