"""E20 main analysis: see protocol.md."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT); R = EXP / "E20_row_gain_controls/runs/20261222_main"; OUT = R / "analysis"
sys.path.insert(0, str(EXP / "E14_cpu_reanalyses/runs/20261220_main/code"))
import a05_a12_lib as L  # noqa: E402
S = L.S; SEED, B = 20261221, 10_000
C80, C60 = L.WRAP60_ANCHORED
FR, ML = "friendly_light__fs20__wrap80__lnon", "mono_light__fs20__wrap80__lnon"
CELL = {"width": C60, "theme_friendly": FR, "theme_mono_light": ML}
BINS = ["negative", "0", "1-2", "3+"]

def ci(x):
    x = x[~np.isnan(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)

def div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

def main():
    t0 = time.time()
    m = pd.read_csv(EXP / "original_archive/data/render_metadata/grid_render_metadata.csv")
    t = m[m.condition.isin([C80, FR, ML])].groupby("rq0_id")[["visual_rows", "continuation_rows", "image_width", "image_height"]].nunique()
    assert len(t) == 552 and (t == 1).all().all()
    cr = m[m.condition.isin([C80, C60])].pivot(index="rq0_id", columns="condition", values="continuation_rows")
    rates, diffs, bal = [], [], []
    W = None
    for key in L.MODELS:
        P = L.load_grid(key, conds={C80, C60, FR, ML})
        for parser in ("strict", "lenient"):
            T = L.by_cond(L.states(P, parser)); base = T[C80]
            if W is None:
                clus = S.snippet_clusters(); idl, wl = [], []
                for lang in L.LANGS:
                    f = base[base.language == lang].sort_index(); idl.append(f.index.to_numpy())
                    wl.append(S.pair_weights(clus[f.snippet_i].to_numpy(), clus[f.snippet_j].to_numpy(), np.random.default_rng(SEED), B))
                ids = np.concatenate(idl); W = np.vstack([np.ones((1, len(ids))), np.concatenate(wl, axis=1)]); del wl   # row 0 = point estimate
            A = base.loc[ids]; lang = A.language.to_numpy(); si, sj = A.snippet_i.to_numpy(), A.snippet_j.to_numpy()
            add = (cr[C60] - cr[C80]); ai, aj = add.loc[si].to_numpy(), add.loc[sj].to_numpy()
            acc = A.accepted.to_numpy(); ch = A.chosen.to_numpy()
            g = np.where(ch == si, ai - aj, aj - ai); g = np.where(acc, g, 0)
            absc = np.abs(A.c.to_numpy())
            q3 = np.quantile(absc[acc], [1/3, 2/3]); q10 = np.quantile(absc[acc], np.arange(1, 10) / 10)
            s3 = np.searchsorted(q3, absc, side="left"); s10 = np.searchsorted(q10, absc, side="left")   # value equal to a cut -> lower group
            gm = {"negative": g < 0, "0": g == 0, "1-2": (g >= 1) & (g <= 2), "3+": g >= 3, "1+": g >= 1, "not 3+": g < 3,
                  "-3 or less": g <= -3, "all": np.ones(len(ids), bool)}
            gm = {k: v & acc for k, v in gm.items()}
            acc_x = {k: T[c].loc[ids].accepted.to_numpy() for k, c in CELL.items()}
            rev_x = {k: acc & acc_x[k] & (T[c].loc[ids].chosen.to_numpy() != ch) for k, c in CELL.items()}
            all4 = acc & acc_x["width"] & acc_x["theme_friendly"] & acc_x["theme_mono_light"]
            # every sum needed = one column
            cols, name = [], {}
            def col(k, v):
                name[k] = len(cols); cols.append(v.astype(float))
            strata = {"all": np.ones(len(ids), bool)}
            strata |= {f"t{h+1}": s3 == h for h in range(3)}; strata |= {f"d{h+1}": s10 == h for h in range(10)}
            strata |= {l: lang == l for l in L.LANGS}; strata |= {"all4": all4}
            for sn, sm in strata.items():
                for b, bm in gm.items():
                    col((sn, b, "acc"), sm & bm)
                    for k in CELL:
                        col((sn, b, k, "both"), sm & bm & acc_x[k]); col((sn, b, k, "rev"), sm & bm & rev_x[k])
            V = np.stack(cols, axis=1); Q = W @ V
            q = lambda *k: Q[:, name[k]]   # noqa: E731
            nm = dict(model=L.NAMES[key], parser=parser)
            def rate(sn, b, k, outcome="reversal"):
                if k == "theme_mean":
                    return (rate(sn, b, "theme_friendly", outcome) + rate(sn, b, "theme_mono_light", outcome)) / 2
                if sn == "lew":
                    return np.mean([rate(l, b, k, outcome) for l in L.LANGS], axis=0)
                return div(q(sn, b, k, "rev"), q(sn, b, k, "both")) if outcome == "reversal" else div(q(sn, b, "acc") - q(sn, b, k, "both"), q(sn, b, "acc"))
            def put(store, x, **kw):
                lo, hi = ci(x[1:]); store.append(dict(**nm, **kw, point=float(x[0]), lo=lo, hi=hi, undefined_draws=int(np.isnan(x[1:]).sum())))
            for sn in ["all", "lew", "all4", "t1", "t2", "t3"]:
                for b in gm:
                    for k in list(CELL) + ["theme_mean"]:
                        for oc in ("reversal", "deferral"):
                            if sn == "all4" and oc == "deferral": continue
                            n = dict(accepted_80=None, accepted_both=None, reversed=None)
                            if sn != "lew" and k != "theme_mean":
                                n = dict(accepted_80=int(q(sn, b, "acc")[0]), accepted_both=int(q(sn, b, k, "both")[0]), reversed=int(q(sn, b, k, "rev")[0]))
                            put(rates, 100 * rate(sn, b, k, oc), stratum=sn, gain_bin=b, change=k, outcome=oc, **n)
            CON = [("3+", "negative"), ("3+", "not 3+"), ("1+", "negative"), ("3+", "-3 or less"), ("1-2", "negative"), ("3+", "0")]
            for sn in ["all", "lew", "all4", "t1", "t2", "t3"]:
                for a, b in CON:
                    for oc in ("reversal", "deferral"):
                        if sn == "all4" and oc == "deferral": continue
                        D = {k: rate(sn, a, k, oc) - rate(sn, b, k, oc) for k in list(CELL) + ["theme_mean"]}
                        for k, x in D.items(): put(diffs, 100 * x, stratum=sn, bin_a=a, bin_b=b, outcome=oc, quantity=f"D[{k}]", unit="pp")
                        for k in ("theme_friendly", "theme_mono_light", "theme_mean"):
                            put(diffs, 100 * (D["width"] - D[k]), stratum=sn, bin_a=a, bin_b=b, outcome=oc, quantity=f"D[width]-D[{k}]", unit="pp")
            for k in list(CELL) + ["theme_mean"]:
                put(diffs, div(rate("all", "3+", k), rate("all", "negative", k)), stratum="all", bin_a="3+", bin_b="negative", outcome="reversal", quantity=f"ratio[{k}]", unit="ratio")
            for b in BINS + ["1+"]:   # width minus theme mean inside one bin
                put(diffs, 100 * (rate("all", b, "width") - rate("all", b, "theme_mean")), stratum="all", bin_a=b, bin_b="", outcome="reversal", quantity="rate[width]-rate[theme_mean]", unit="pp")
            for a, b in (("3+", "negative"), ("1+", "negative"), ("3+", "-3 or less")):   # Mantel-Haenszel risk difference
                for lab, sts in (("tertiles", [f"t{h}" for h in (1, 2, 3)]), ("tenths", [f"d{h}" for h in range(1, 11)])):
                    mh = {}
                    for k in CELL:
                        num = den = 0.0
                        for s in sts:
                            n1, n0 = q(s, a, k, "both"), q(s, b, k, "both"); x1, x0 = q(s, a, k, "rev"), q(s, b, k, "rev"); n = n1 + n0; ok = n > 0
                            num = num + np.where(ok, (x1 * n0 - x0 * n1) / np.where(ok, n, 1), 0); den = den + np.where(ok, n1 * n0 / np.where(ok, n, 1), 0)
                        mh[k] = div(num, den)
                    mh["theme_mean"] = (mh["theme_friendly"] + mh["theme_mono_light"]) / 2
                    for k, x in mh.items(): put(diffs, 100 * x, stratum=f"adjusted_{lab}", bin_a=a, bin_b=b, outcome="reversal", quantity=f"D[{k}]", unit="pp")
                    put(diffs, 100 * (mh["width"] - mh["theme_mean"]), stratum=f"adjusted_{lab}", bin_a=a, bin_b=b, outcome="reversal", quantity="D[width]-D[theme_mean]", unit="pp")
                    if lab == "tertiles":
                        crude = rate("all", a, "width") - rate("all", b, "width")
                        put(diffs, 100 * (crude - mh["width"]), stratum="crude_minus_adjusted_tertiles", bin_a=a, bin_b=b, outcome="reversal", quantity="D[width]", unit="pp")
            for h in range(3):
                for b in BINS:
                    x = absc[gm[b] & (s3 == h)]
                    bal.append(dict(**nm, tertile=h + 1, gain_bin=b, n_accepted_80=len(x), mean_abs_c=x.mean() if len(x) else np.nan, median_abs_c=np.median(x) if len(x) else np.nan, cut_low=q3[0], cut_high=q3[1]))
        print(key, f"{time.time()-t0:.0f}s", flush=True)
    RT, DT = pd.DataFrame(rates), pd.DataFrame(diffs)
    RT.to_csv(OUT / "e20_rates.csv", index=False); DT.to_csv(OUT / "e20_differences.csv", index=False); pd.DataFrame(bal).to_csv(OUT / "e20_confidence_balance.csv", index=False)
    old = pd.read_csv(EXP / "E15_supplement/runs/20261221_main/analysis/C4_row_gain/c4_reversal_by_row_gain.csv")
    old = old[(old.scope == "pooled_pairs") & old.gain_bin.isin(BINS + ["all"])]
    x = RT[(RT.stratum == "all") & (RT.change == "width") & (RT.outcome == "reversal")].merge(old, on=["model", "parser", "gain_bin"])
    ok = len(x) == 50 and (x.reversed == x.n_reversed).all() and (x.accepted_both == x.n_accepted_both).all() and np.nanmax(np.abs(x.lo - x.reversal_lo)) < 1e-9 and np.nanmax(np.abs(x.hi - x.reversal_hi)) < 1e-9
    print("C4 width table reproduced (counts and intervals):", ok); assert ok
    s = lambda d: d.apply(lambda r: f"{r.point:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1)   # noqa: E731
    st = DT[(DT.parser == "strict") & (DT.outcome == "reversal")].copy(); st["v"] = s(st)
    rr = RT[(RT.parser == "strict") & (RT.outcome == "reversal")].copy(); rr["v"] = rr.apply(lambda r: f"{r.reversed:.0f}/{r.accepted_both:.0f}={r.point:.1f}", axis=1)
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 500)
    order = [L.NAMES[k] for k in L.MODELS]
    print(rr[(rr.stratum == "all") & (rr.change != "theme_mean")].pivot(index=["model", "change"], columns="gain_bin", values="v")[BINS + ["-3 or less", "all"]].reindex(order, level=0))
    for sn in ("all", "lew", "all4", "adjusted_tertiles", "adjusted_tenths"):
        z = st[(st.stratum == sn) & (st.bin_a == "3+") & st.bin_b.isin(["negative", "-3 or less"])]
        print("\n##", sn); print(z[~z.quantity.str.contains("ratio")].pivot(index=["bin_b", "quantity"], columns="model", values="v")[order])
    print("\n## 1+ - negative"); z = st[(st.bin_a == "1+") & (st.bin_b == "negative") & st.stratum.isin(["all", "adjusted_tertiles"])]; print(z.pivot(index=["stratum", "quantity"], columns="model", values="v")[order])
    print("\n## tertiles, width"); print(rr[rr.stratum.isin(["t1", "t2", "t3"]) & (rr.change == "width")].pivot(index=["model", "stratum"], columns="gain_bin", values="v")[BINS + ["all"]].reindex(order, level=0))
    print(st[st.stratum.isin(["t1", "t2", "t3"]) & (st.bin_a == "3+") & (st.bin_b == "negative") & (st.quantity == "D[width]")].pivot(index="stratum", columns="model", values="v")[order])
    print("\n## ratios"); print(st[st.quantity.str.startswith("ratio")].pivot(index="quantity", columns="model", values="v")[order])
    print(f"E20_MAIN_OK {time.time()-t0:.0f}s")
main()
