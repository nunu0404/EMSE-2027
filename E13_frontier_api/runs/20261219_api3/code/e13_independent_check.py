#!/usr/bin/env python3
"""Independent recomputation of E13 point estimates from the raw files (pandas only, no shared code with
e13_analyze.py except the gold file). Compares with analysis/estimates.csv; prints E13_INDEPENDENT_OK."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import json, sys
from pathlib import Path
import pandas as pd
RUN = Path(__file__).resolve().parents[1]
gold = pd.read_csv(_REPRO_ROOT + "/labels_dorn_corrected/E2_scoring_ONLY.csv").set_index("protocol_pair_id").human_preference
est = pd.read_csv(RUN / "analysis/estimates.csv")
worst = 0.0; n = 0
for m in ("opus55", "haiku55", "sol62"):
    df = pd.DataFrame([json.loads(x) for x in open(RUN / f"raw/{m}.jsonl")])
    for parser in ("lenient", "strict"):
        letter = df[f"{parser}_choice"]
        # map letter -> snippet by the printed labels
        df["ch"] = [None if l not in ("A", "B") else (f if l == fl else s)
                    for l, f, s, fl in zip(letter, df["first"], df.second, df.first_label)]
        w = df.pivot_table(index=["pair", "language"], columns=["condition", "order"], values="ch", aggfunc="first")
        # pivot_table drops pairs whose every verdict is missing (e.g. all 12 calls refused): put them back
        full = pd.MultiIndex.from_frame(df[["pair", "language"]].drop_duplicates().sort_values("pair"))
        w = w.reindex(full)
        assert len(w) == 883
        res = {}
        for lang, g in w.groupby(level="language"):
            hp = gold.loc[g.index.get_level_values("pair")].to_numpy()
            def lvl(c):
                ab, ba = g[(c, "AB")], g[(c, "BA")]
                acc = ab.notna() & ba.notna() & (ab == ba)
                cor = acc & (ab.to_numpy() == hp)
                return 100 * (1 - acc.mean()), 100 * cor.mean()
            def flip(a, b):
                num = den = 0
                for o in ("AB", "BA"):
                    x, y = g[(a, o)], g[(b, o)]
                    both = x.notna() & y.notna(); den += both.sum(); num += (both & (x != y)).sum()
                return 100 * num / den
            sb, eb = lvl("base"); ss, es = lvl("source")
            r = {"base:S": sb, "base:E": eb, "source:S": ss, "dS_image_minus_source": sb - ss, "dE_image_minus_source": eb - es,
                 "flip_blur4": flip("base", "blur4"), "flip_wrap60": flip("base", "wrap60"), "flip_repeat": flip("base", "repeat")}
            # E2 cells: X = first snippet of order AB
            X = pd.Series([p for p in g.index.get_level_values("pair")]).map(
                df[(df.condition == "base") & (df.order == "AB")].set_index("pair")["first"]).to_numpy()
            c = {k: (g[v].to_numpy() == X).astype(float) for k, v in
                 {"XYA": ("base", "AB"), "YXB": ("base", "BA"), "XYB": ("labelswap", "AB"), "YXA": ("labelswap", "BA")}.items()}
            ok = g[[("base", "AB"), ("base", "BA"), ("labelswap", "AB"), ("labelswap", "BA")]].notna().all(axis=1).to_numpy()
            r["position_effect"] = 100 * ((c["XYA"] + c["XYB"] - c["YXA"] - c["YXB"]) / 2)[ok].mean()
            r["label_effect"] = 100 * ((c["XYA"] - c["XYB"] + c["YXA"] - c["YXB"]) / 2)[ok].mean()
            res[lang] = r
        for k in res["java"]:
            vals = {**{l: res[l][k] for l in res}, "equal_weight_mean": sum(res[l][k] for l in res) / 3}
            for lang, v in vals.items():
                e = est[(est.model == m) & (est.parser == parser) & (est.estimand == k) & (est.language == lang)].estimate
                assert len(e) == 1, (m, parser, k, lang)
                d_ = abs(e.iloc[0] - v); worst = max(worst, d_); n += 1
                if d_ > 1e-9: print("DIFF", m, parser, k, lang, round(e.iloc[0], 4), round(v, 4))
print(f"compared {n} values; max |diff| = {worst:.2e}")
print("E13_INDEPENDENT_OK" if worst < 1e-9 else "E13_INDEPENDENT_MISMATCH")
