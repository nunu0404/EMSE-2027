#!/usr/bin/env python3
"""E14 A05 -- legibility thread (RQ4a): D under blur, yield loss = coverage loss?, transcription F1 vs grid verdicts.
Exploratory / post hoc. CPU only, no model call. Writes analysis/A05/ and analysis/A05/validation.log
(marker E14_A05_OK). The E10 part of A05 is not done here (E10 still running).

Part 1 (five-judge grid, labels_dorn_corrected, 2,938 pairs, strict parser primary, lenient alongside):
  per judge x condition x language: coverage (1 - S), conditional accuracy K, yield E = coverage x K, D (order-averaged
  agreement, exact-zero averaged margin = 0.5 credit); change against the baseline rendering for all 16 contrasts with
  the E7 bootstrap (stats.py pair weights, seed 20261216, 10,000 replicates, equal-weight language mean) and Holm over
  the 16 contrasts within judge x parser x language x metric (as e7b_analyze.py). Yield change split exactly into
    dE = dCov * (K_base + K_cond)/2  [coverage term]  +  dK * (Cov_base + Cov_cond)/2  [accuracy term]
  (midpoint decomposition; identity E = Cov x K). Also 3 x 3 state transitions baseline -> condition (pair counts).
Part 2 (legibility link, lenient parser = archive parser as in E9/E9X): transcription token F1 (E9 main run for
  Gemma4-12B, E9X for InternVL3.5-8B; analysis_dornfix transcript_level.csv, not recomputed) joined to the judge's
  own five-judge-grid verdicts (baseline, sigma 1, 2, 4). Tables and bootstrap as e9x_analyze.py (dornfix copy):
  same-source groups within language, 2,000 replicates, seed 20261217, product weights for pairs, equal-weight
  language mean. For InternVL3.5 this reproduces the E9X tables (check below); for Gemma4 it replaces the archived
  verdicts of the E9 main run by the grid verdicts (48 GB grid run; the 24 GB run of the same judge as sensitivity)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a05_a12_lib as L  # noqa: E402

S = L.S
OUT = L.ANA / "A05"
OUT.mkdir(parents=True, exist_ok=True)
log = L.Log(OUT / "validation.log")
L.env_ok()
E9 = L.EXP / "E9_self_legibility/runs"


# ---------------------------------------------------------------- part 1
def part1():
    rows, drows, trows = [], [], []
    for key in L.MODELS:
        P = L.load_grid(key)
        for parser in ("strict", "lenient"):
            X = L.states(P, parser)
            T = L.by_cond(X)
            W = L.grid_weights(T[L.BASE])
            boots = {}
            for lang in L.LANGS:
                ids, w = W[lang]
                for c, q in T.items():
                    q = q.loc[ids]
                    acc = q.accepted.to_numpy(float); cor = q.correct.to_numpy(float); d = q.d.to_numpy(float)
                    one = np.ones(len(q))
                    for k, (num, den) in {"cov": (acc, one), "K": (cor, acc), "E": (cor, one), "D": (d, one)}.items():
                        boots[(lang, c, k)] = L.ratio_boot(num, den, w)
            for c in L.ALL_CONDS:
                for k in ("cov", "K", "E", "D"):
                    boots[("mean", c, k)] = (np.mean([boots[(l, c, k)][0] for l in L.LANGS]),
                                             np.mean([boots[(l, c, k)][1] for l in L.LANGS], axis=0))
            for lang in L.LANGS + ["mean"]:
                for c in L.ALL_CONDS:
                    r = dict(model=L.NAMES[key], parser=parser, language=lang, condition=c)
                    for k in ("cov", "K", "E", "D"):
                        pt, bt = boots[(lang, c, k)]
                        r[k], (r[k + "_lo"], r[k + "_hi"]) = pt, S.ci(bt)
                    rows.append(r)
                fam = {}
                for k in ("cov", "K", "E", "D"):
                    ps = {}
                    for c in L.CONTRASTS:
                        pt = boots[(lang, c, k)][0] - boots[(lang, L.BASE, k)][0]
                        bt = boots[(lang, c, k)][1] - boots[(lang, L.BASE, k)][1]
                        ps[c] = S.boot_p(bt)
                        fam[(c, k)] = (pt, bt, ps[c])
                    h = S.holm(ps)
                    for c in L.CONTRASTS:
                        fam[(c, k)] = fam[(c, k)] + (h[c],)
                for c in L.CONTRASTS:
                    cb, cc = boots[(lang, L.BASE, "cov")], boots[(lang, c, "cov")]
                    kb, kc = boots[(lang, L.BASE, "K")], boots[(lang, c, "K")]
                    if lang == "mean":   # equal-weight mean of the per-language terms (keeps the identity exact)
                        def term(l, which):
                            a_b, a_c = boots[(l, L.BASE, "cov")], boots[(l, c, "cov")]
                            k_b, k_c = boots[(l, L.BASE, "K")], boots[(l, c, "K")]
                            if which == "cov":
                                return ((a_c[0] - a_b[0]) * (k_b[0] + k_c[0]) / 2, (a_c[1] - a_b[1]) * (k_b[1] + k_c[1]) / 2)
                            return ((k_c[0] - k_b[0]) * (a_b[0] + a_c[0]) / 2, (k_c[1] - k_b[1]) * (a_b[1] + a_c[1]) / 2)
                        ct = (np.mean([term(l, "cov")[0] for l in L.LANGS]), np.mean([term(l, "cov")[1] for l in L.LANGS], axis=0))
                        at = (np.mean([term(l, "acc")[0] for l in L.LANGS]), np.mean([term(l, "acc")[1] for l in L.LANGS], axis=0))
                    else:
                        ct = ((cc[0] - cb[0]) * (kb[0] + kc[0]) / 2, (cc[1] - cb[1]) * (kb[1] + kc[1]) / 2)
                        at = ((kc[0] - kb[0]) * (cb[0] + cc[0]) / 2, (kc[1] - kb[1]) * (cb[1] + cc[1]) / 2)
                    dE = fam[(c, "E")][0]
                    assert abs(ct[0] + at[0] - dE) < 1e-12, (key, parser, lang, c)
                    r = dict(model=L.NAMES[key], parser=parser, language=lang, condition=c)
                    for k in ("cov", "K", "E", "D"):
                        pt, bt, p, hp = fam[(c, k)]
                        lo, hi = S.ci(bt)
                        r.update({f"d{k}_pp": 100 * pt, f"d{k}_lo": 100 * lo, f"d{k}_hi": 100 * hi, f"d{k}_p": p,
                                  f"d{k}_holm_p": hp})
                    r.update(dict(dE_coverage_term_pp=100 * ct[0], dE_coverage_term_lo=100 * S.ci(ct[1])[0],
                                  dE_coverage_term_hi=100 * S.ci(ct[1])[1], dE_accuracy_term_pp=100 * at[0],
                                  dE_accuracy_term_lo=100 * S.ci(at[1])[0], dE_accuracy_term_hi=100 * S.ci(at[1])[1],
                                  coverage_share_of_dE=ct[0] / dE if dE != 0 else np.nan))
                    drows.append(r)
            # 3 x 3 transitions, pooled over languages (pair counts)
            b = T[L.BASE]
            for c in L.CONTRASTS:
                t = T[c].loc[b.index]
                ct = pd.crosstab(b.state, t.state).reindex(index=["correct", "wrong", "deferred"],
                                                            columns=["correct", "wrong", "deferred"], fill_value=0)
                r = dict(model=L.NAMES[key], parser=parser, condition=c, n_pairs=len(b))
                for x in ct.index:
                    for y in ct.columns:
                        r[f"{x}->{y}"] = int(ct.loc[x, y])
                r["net_correct_change"] = int(ct["correct"].sum() - ct.loc["correct"].sum())
                r["net_via_deferral"] = int(ct.loc["deferred", "correct"] - ct.loc["correct", "deferred"])
                r["net_via_wrong"] = int(ct.loc["wrong", "correct"] - ct.loc["correct", "wrong"])
                r["accepted_both_reversed"] = int((b.accepted & t.accepted & (b.chosen != t.chosen)).sum())
                trows.append(r)
    R, D, TR = pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(trows)
    R.to_csv(OUT / "grid_levels.csv", index=False)
    D.to_csv(OUT / "grid_change_and_yield_decomposition.csv", index=False)
    TR.to_csv(OUT / "grid_state_transitions.csv", index=False)
    # check against the reported E7 analysis (analysis_dornfix/delta_vs_baseline.csv): dS, dE, dD and intervals
    ref = pd.read_csv(L.GRID / "analysis_dornfix/delta_vs_baseline.csv")
    ref = ref.assign(language=ref.language.replace({"equal_weight_mean": "mean"}))
    mx = 0.0; n = 0
    for k_ref, k_me, sign in (("S", "cov", -1), ("E", "E", 1), ("D", "D", 1)):
        q = ref[ref.metric == k_ref].merge(D, on=["model", "parser", "language", "condition"])
        assert len(q) == 5 * 2 * 4 * 16
        dv = np.abs(q.delta_pp - sign * q[f"d{k_me}_pp"]).max()
        dl = np.abs((q.lo_pp if sign == 1 else -q.hi_pp) - q[f"d{k_me}_lo"]).max()
        dh = np.abs(q.holm_p - q[f"d{k_me}_holm_p"]).max()
        mx = max(mx, dv, dl, dh); n += len(q)
    log(f"Part 1 check vs E7 analysis_dornfix/delta_vs_baseline.csv (dS=-dCov, dE, dD; point, lower bound, Holm p): "
        f"{n} rows, max abs deviation {mx:.2e}")
    assert mx < 1e-9
    return R, D, TR


# ---------------------------------------------------------------- part 2
def part2():
    snip = pd.read_csv(L.LABELS / "snippets_552_with_human_ratings.csv", keep_default_na=False).set_index("rq0_id")
    code = snip.raw_code; group = code.str.split().str.join(" "); lang = snip.language
    P = pd.read_csv(L.LABELS / "rq2_pairs_3000_seed42.csv", keep_default_na=False).set_index("protocol_pair_id")
    rng = np.random.default_rng(20261217); REPS = 2000
    gkeys = {l: np.unique(group[lang == l]) for l in L.LANGS}
    GW = {l: rng.multinomial(len(gkeys[l]), np.ones(len(gkeys[l])) / len(gkeys[l]), size=REPS) for l in L.LANGS}
    PW = {}
    for l in L.LANGS:
        g = P[P.language == l]; i = np.searchsorted(gkeys[l], group[g.snippet_i]); j = np.searchsorted(gkeys[l], group[g.snippet_j])
        w = (GW[l][:, i] * GW[l][:, j]).astype(float); w[:, i == j] = GW[l][:, i[i == j]]; PW[l] = (g.index, w)

    def pair_boot(values, mask):
        pts, bs, n = [], [], 0
        for l in L.LANGS:
            idx, w = PW[l]; v = values.reindex(idx).to_numpy(float); ok = mask.reindex(idx).to_numpy(bool) & ~np.isnan(v); n += int(ok.sum())
            if not ok.any():
                pts.append(np.nan); bs.append(np.full(REPS, np.nan)); continue
            pts.append(v[ok].mean())
            with np.errstate(invalid="ignore", divide="ignore"):
                bs.append((w[:, ok] * v[ok]).sum(1) / w[:, ok].sum(1))
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore")
            b = np.nanmean(bs, axis=0)
            lo, hi = (np.nanquantile(b, [.025, .975]) if (~np.isnan(b)).any() else (np.nan, np.nan))
            return n, float(np.nanmean(pts)) if n else np.nan, lo, hi

    TL = {"Gemma4-12B": E9 / "20261218_main/analysis_dornfix/transcript_level.csv",
          "InternVL3.5-8B": E9 / "20261219_internvl3_5/analysis_dornfix/transcript_level.csv"}
    VERD = {"Gemma4-12B (grid 48 GB)": ("gemma4", L.RAW["gemma4"], "Gemma4-12B"),
            "Gemma4-12B (24 GB run)": ("gemma4", L.RAW_GEMMA4_24GB, "Gemma4-12B"),
            "InternVL3.5-8B (grid 48 GB)": ("internvl3_5", L.RAW["internvl3_5"], "InternVL3.5-8B")}
    SIGF = {0: L.BASE, 1: "gaussian_sigma_1", 2: "gaussian_sigma_2", 4: "gaussian_sigma_4"}
    ntok_col = {}
    PL, TR, AS, SUM = [], [], [], []
    for label, (key, raw, tname) in VERD.items():
        T = pd.read_csv(TL[tname], usecols=["model", "rq0_id", "sigma_px", "token_f1", "source_tokens"])
        T = T[T.model == tname]; assert len(T) == 2208
        F1 = T.pivot(index="rq0_id", columns="sigma_px", values="token_f1")
        ntok = T.drop_duplicates("rq0_id").set_index("rq0_id").source_tokens
        plen = np.maximum(ntok[P.snippet_i].to_numpy(), ntok[P.snippet_j].to_numpy())
        lt = pd.Series("", index=P.index)
        for l in L.LANGS:
            m = (P.language == l).to_numpy(); q = np.quantile(plen[m], [1 / 3, 2 / 3])
            lt[m] = np.select([plen[m] <= q[0], plen[m] <= q[1]], ["short", "medium"], "long")
        X = L.states(L.to_pairs(L.load_calls(raw, key, list(SIGF.values())), L.gold_pairs()), "lenient")
        Tc = L.by_cond(X)
        pl = {}
        for s, cnd in SIGF.items():
            q = Tc[cnd].loc[P.index]
            fi = F1[s].reindex(P.snippet_i).to_numpy(); fj = F1[s].reindex(P.snippet_j).to_numpy()
            pl[s] = pd.DataFrame({"language": P.language.to_numpy(), "length_tercile": lt.to_numpy(), "state": q.state.to_numpy(),
                                  "accepted": q.accepted.to_numpy(), "chosen": q.chosen.to_numpy(), "min_f1": np.minimum(fi, fj),
                                  "mean_f1": (fi + fj) / 2}, index=P.index)
            PL.append(pl[s].assign(verdicts=label, sigma_px=s).reset_index(names="pair"))
        for s in (1, 2, 4):
            b, t = pl[0], pl[s]; dmin = t.min_f1 - b.min_f1; dmean = t.mean_f1 - b.mean_f1
            subsets = [("all", "all", pd.Series(True, index=b.index))] + [("language", l, b.language == l) for l in L.LANGS] + \
                      [("length", k, b.length_tercile == k) for k in ("short", "medium", "long")]
            for kind, lab, sub in subsets:
                for x in ("correct", "wrong", "deferred"):
                    for y in ("correct", "wrong", "deferred"):
                        m = sub & (b.state == x) & (t.state == y); n, pmin, lo, hi = pair_boot(dmin, m); _, pmean, lo2, hi2 = pair_boot(dmean, m)
                        _, bmin, _, _ = pair_boot(b.min_f1, m); _, tmin, _, _ = pair_boot(t.min_f1, m)
                        TR.append({"verdicts": label, "to_sigma_px": s, "subset_kind": kind, "subset": lab, "state_baseline": x,
                                   "state_blurred": y, "n_pairs": int(m.sum()), "n_with_f1": n, "min_f1_baseline": bmin,
                                   "min_f1_blurred": tmin, "delta_min_f1": pmin, "delta_min_lo": lo, "delta_min_hi": hi,
                                   "delta_mean_f1": pmean, "delta_mean_lo": lo2, "delta_mean_hi": hi2})
            both = b.accepted & t.accepted; rev = both & (b.chosen != t.chosen)
            for lab, m in (("both_accepted_same_choice", both & ~rev), ("both_accepted_reversed", rev),
                           ("newly_accepted", ~b.accepted & t.accepted), ("newly_deferred", b.accepted & ~t.accepted),
                           ("never_accepted", ~b.accepted & ~t.accepted)):
                n, pmin, lo, hi = pair_boot(dmin, m); _, pmean, lo2, hi2 = pair_boot(dmean, m)
                _, bmin, _, _ = pair_boot(b.min_f1, m); _, tmin, _, _ = pair_boot(t.min_f1, m)
                AS.append({"verdicts": label, "to_sigma_px": s, "group": lab, "n_pairs": int(m.sum()), "min_f1_baseline": bmin,
                           "min_f1_blurred": tmin, "delta_min_f1": pmin, "lo": lo, "hi": hi, "delta_mean_f1": pmean,
                           "lo_mean": lo2, "hi_mean": hi2})
        for s in SIGF:
            d = pl[s]
            for x in ("correct", "wrong", "deferred"):
                n, p, lo, hi = pair_boot(d.min_f1, d.state == x)
                AS.append({"verdicts": label, "to_sigma_px": s, "group": f"state_{x}_at_this_sigma", "n_pairs": int((d.state == x).sum()),
                           "min_f1_blurred": p, "lo": lo, "hi": hi})
        b, t = pl[0], pl[4]
        SUM.append(dict(verdicts=label, pairs=len(b), accepted_base=int(b.accepted.sum()), accepted_sigma4=int(t.accepted.sum()),
                        correct_base=int((b.state == "correct").sum()), correct_sigma4=int((t.state == "correct").sum()),
                        both_accepted=int((b.accepted & t.accepted).sum()),
                        both_accepted_reversed=int((b.accepted & t.accepted & (b.chosen != t.chosen)).sum()),
                        newly_deferred=int((b.accepted & ~t.accepted).sum()), newly_accepted=int((~b.accepted & t.accepted).sum())))
    pd.concat(PL).to_csv(OUT / "legibility_pair_level.csv", index=False)
    TR, AS, SUM = pd.DataFrame(TR), pd.DataFrame(AS), pd.DataFrame(SUM)
    TR.to_csv(OUT / "legibility_transitions.csv", index=False)
    AS.to_csv(OUT / "legibility_acceptance_groups.csv", index=False)
    # InternVL3.5 must reproduce E9X analysis_dornfix (same verdict source, same code path)
    ref = pd.read_csv(E9 / "20261219_internvl3_5/analysis_dornfix/transitions.csv")
    me = TR[TR.verdicts == "InternVL3.5-8B (grid 48 GB)"].drop(columns="verdicts")
    q = ref.drop(columns="model").merge(me, on=["to_sigma_px", "subset_kind", "subset", "state_baseline", "state_blurred"], suffixes=("_ref", ""))
    num = ["n_pairs", "n_with_f1", "min_f1_baseline", "min_f1_blurred", "delta_min_f1", "delta_min_lo", "delta_min_hi", "delta_mean_f1"]
    dev = max(float(np.nanmax(np.abs(q[c + "_ref"] - q[c]))) for c in num)
    log(f"Part 2 check: InternVL3.5 transitions vs E9X analysis_dornfix/transitions.csv: {len(q)} of {len(ref)} rows matched, "
        f"max abs deviation {dev:.2e}")
    assert len(q) == len(ref) == 189 and dev < 1e-12
    # Gemma4 archived-verdict link of the E9 main run, for the side-by-side table
    arch = pd.read_csv(E9 / "20261218_main/analysis_dornfix/transitions.csv")
    arch = arch[(arch.model == "Gemma4-12B")].assign(verdicts="Gemma4-12B (archived reduced grid, E9 main)").drop(columns="model")
    side = pd.concat([TR, arch[TR.columns]], ignore_index=True)
    side = side[(side.to_sigma_px == 4) & (side.subset == "all")]
    side.to_csv(OUT / "legibility_sigma4_nine_cells_grid_vs_archive.csv", index=False)
    return TR, AS, SUM


R, D, TR = part1()
TR2, AS, SUM = part2()

# ---------------------------------------------------------------- headline table
F1S = {"Gemma4-12B": E9 / "20261218_main/analysis_dornfix/transcript_summary.csv",
       "InternVL3.5-8B": E9 / "20261219_internvl3_5/analysis_dornfix/transcript_summary.csv"}
F1C = {"Gemma4-12B": E9 / "20261218_main/analysis_dornfix/transcript_contrasts.csv",
       "InternVL3.5-8B": E9 / "20261219_internvl3_5/analysis_dornfix/transcript_contrasts.csv"}
H = []
for key in L.MODELS:
    nm = L.NAMES[key]
    for parser in ("strict", "lenient"):
        r = D[(D.model == nm) & (D.parser == parser) & (D.language == "mean") & (D.condition == "gaussian_sigma_4")].iloc[0]
        lv = R[(R.model == nm) & (R.parser == parser) & (R.language == "mean")].set_index("condition")
        t = TR[(TR.model == nm) & (TR.parser == parser) & (TR.condition == "gaussian_sigma_4")].iloc[0]
        h = dict(model=nm, parser=parser, D_base=100 * lv.loc[L.BASE, "D"], D_sigma4=100 * lv.loc["gaussian_sigma_4", "D"],
                 dD_pp=r.dD_pp, dD_lo=r.dD_lo, dD_hi=r.dD_hi, dD_holm_p=r.dD_holm_p, dE_pp=r.dE_pp, dE_lo=r.dE_lo, dE_hi=r.dE_hi,
                 dE_holm_p=r.dE_holm_p, dCov_pp=r.dcov_pp, dK_pp=r.dK_pp, dK_lo=r.dK_lo, dK_hi=r.dK_hi, dK_holm_p=r.dK_holm_p,
                 dE_coverage_term_pp=r.dE_coverage_term_pp, dE_accuracy_term_pp=r.dE_accuracy_term_pp,
                 coverage_share_of_dE=r.coverage_share_of_dE, net_correct_change=t.net_correct_change,
                 net_via_deferral=t.net_via_deferral, net_via_wrong=t.net_via_wrong)
        if nm in F1S:
            s = pd.read_csv(F1S[nm]); s = s[(s.model == nm) & (s.metric == "token_f1")].set_index("sigma_px")
            c = pd.read_csv(F1C[nm]); c = c[(c.model == nm) & (c.metric == "token_f1") & (c.contrast == "sigma4-baseline")].iloc[0]
            h.update(f1_base=s.loc[0, "mean"], f1_sigma4=s.loc[4, "mean"], df1=c["diff"], df1_lo=c.lo, df1_hi=c.hi)
        H.append(h)
H = pd.DataFrame(H)
H.to_csv(OUT / "headline_sigma4.csv", index=False)
SUM.to_csv(OUT / "legibility_summary_sigma4.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
log("\n== sigma=4 vs baseline, equal-weight language mean (pp) ==")
log(H.round(3).to_string(index=False))
log("\n== yield change at all 16 contrasts, strict, language mean: dE, coverage term, accuracy term (pp), Holm p of dE ==")
q = D[(D.parser == "strict") & (D.language == "mean")]
log(q.pivot(index="condition", columns="model", values="dE_pp").round(1).to_string())
log(q.pivot(index="condition", columns="model", values="dE_coverage_term_pp").round(1).to_string())
log(q.pivot(index="condition", columns="model", values="dE_accuracy_term_pp").round(1).to_string())
log(q.pivot(index="condition", columns="model", values="dE_holm_p").round(3).to_string())
log("\n== legibility link, lenient, baseline -> sigma 4 ==")
log(SUM.to_string(index=False))
log(AS[(AS.to_sigma_px == 4) & ~AS.group.str.startswith("state_")].round(3).to_string(index=False))
log(TR2[(TR2.to_sigma_px == 4) & (TR2.subset == "all")].drop(columns=["subset_kind", "subset"]).round(3).to_string(index=False))
log("\nNot done: the E10 part of A05 (E10 still running; protocol: E10 frozen analysis only).")
log.write("E14_A05_OK")
