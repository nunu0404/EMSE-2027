"""POST HOC (added after the main result was seen): theme changes reverse few pairs, so the same split is applied to every
other single change of the grid that keeps the number of rows: 24 px glyphs and blur 1/2/4 px. Strict parser. Same bins, weights."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import sys, numpy as np, pandas as pd
sys.dont_write_bytecode = True
EXP = _REPRO_ROOT + "/"; sys.path.insert(0, EXP + "E14_cpu_reanalyses/runs/20261220_main/code")
import a05_a12_lib as L
S = L.S; C80, C60 = L.WRAP60_ANCHORED; OUT = EXP + "E20_row_gain_controls/runs/20261222_main/analysis/"
X = {"width 60": C60, "Friendly": "friendly_light__fs20__wrap80__lnon", "Mono-light": "mono_light__fs20__wrap80__lnon", "24 px": "monokai_dark__fs24__wrap80__lnon",
     "blur 1": "gaussian_sigma_1", "blur 2": "gaussian_sigma_2", "blur 4": "gaussian_sigma_4"}
m = pd.read_csv(EXP + "original_archive/data/render_metadata/grid_render_metadata.csv")
print("rows and wrapped rows equal to baseline:", {k: bool((lambda a, b: (a.visual_rows == b.visual_rows).all() and (a.continuation_rows == b.continuation_rows).all())(m[m.condition == C80].set_index("rq0_id").sort_index(), m[m.condition == c].set_index("rq0_id").sort_index())) if (m.condition == c).any() else "not in table" for k, c in X.items()})
cr = m[m.condition.isin([C80, C60])].pivot(index="rq0_id", columns="condition", values="continuation_rows"); add = cr[C60] - cr[C80]
cl = S.snippet_clusters(); rows = []; W = None
ci = lambda x: np.nanpercentile(x, [2.5, 97.5])
for key in L.MODELS:
    T = L.by_cond(L.states(L.load_grid(key, conds={C80, *X.values()}), "strict")); b = T[C80]
    if W is None:
        fr = [b[b.language == l].sort_index() for l in L.LANGS]; ids = np.concatenate([f.index for f in fr])
        W = np.vstack([np.ones(len(ids)), np.concatenate([S.pair_weights(cl[f.snippet_i].to_numpy(), cl[f.snippet_j].to_numpy(), np.random.default_rng(20261221), 10000) for f in fr], axis=1)])
    A = b.loc[ids]; ch = A.chosen.to_numpy(); acc = A.accepted.to_numpy(); ai, aj = add[A.snippet_i].to_numpy(), add[A.snippet_j].to_numpy()
    g = np.where(ch == A.snippet_i.to_numpy(), ai - aj, aj - ai); D = {}
    for k, c in X.items():
        Q = T[c].loc[ids]; both = acc & Q.accepted.to_numpy(); rev = both & (Q.chosen.to_numpy() != ch); r = {}
        for bn, bm in (("3+", g >= 3), ("negative", g < 0), ("all", g == g)):
            with np.errstate(all="ignore"): r[bn] = (W @ (rev & bm)) / (W @ (both & bm))
            r[bn + "n"] = f"{int((rev & bm).sum())}/{int((both & bm).sum())}"
        D[k] = 100 * (r["3+"] - r["negative"]); lo, hi = ci(D[k][1:]); x = D["width 60"] - D[k]; l2, h2 = ci(x[1:])
        rows.append(dict(model=L.NAMES[key], change=k, reversed_all=r["alln"], rate_all=100 * r["all"][0], reversed_3plus=r["3+n"], reversed_negative=r["negativen"], D=D[k][0], D_lo=lo, D_hi=hi, width_minus_this=x[0], wm_lo=l2, wm_hi=h2))
d = pd.DataFrame(rows); d.to_csv(OUT + "e20_posthoc_other_changes.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.1f}".format); print(d.to_string(index=False)); print("E20_POSTHOC_OK")
