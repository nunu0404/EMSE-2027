#!/usr/bin/env python3
"""Blur dose analysis: sigma 1 and 2 (this run) + sigma 4 (re-used from the E5 main run, read-only).
Per model and blur level: baseline-consistent ("original preferred"), changed-consistent, order-discordant and
parse-failure rates, net baseline preference; paired differences between levels on the same sources.
Source-cluster bootstrap, seed 20261216, 10,000 replicates, equal-weight language mean."""
import json, re, sys, argparse
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2] / "common"))
import stats
ap = argparse.ArgumentParser(); ap.add_argument("--parser", default="strict"); a = ap.parse_args()
out = RUN / ("analysis" if a.parser == "strict" else "analysis_lenient"); out.mkdir(exist_ok=True)
V = re.compile(r"FINAL_VERDICT: ([AB])"); VL = re.compile(r"FINAL_VERDICT\s*:\s*([AB])")
def choice(t):
    if a.parser == "strict":
        m = V.fullmatch(t.strip()); return m.group(1) if m else None
    m = VL.findall(t); return m[-1] if m else None
MODELS = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B"}; LEVELS = ["gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"]
LANGS = ["java", "python", "cuda"]; CATS = ["baseline_consistent", "changed_consistent", "order_discordant", "parse_failure"]
expected = {json.loads(l)["call_id"] for l in open(RUN / "calls/e5b_calls.jsonl")}
log, recs = [], []
for mk in MODELS:
    new = [json.loads(l) for l in open(RUN / f"raw/{mk}__e5b_calls.jsonl")]
    ids = [r["call_id"] for r in new]
    old = [r for r in map(json.loads, open(RUN.parent / f"20261216_main/raw/{mk}__e5_calls.jsonl")) if r["factor"] == "gaussian_sigma_4"]
    log.append(f"{mk}: new calls {len(new)} duplicates {len(ids) - len(set(ids))} missing {len(expected - set(ids))} unexpected {len(set(ids) - expected)} "
               f"error log {(RUN / f'raw/{mk}__e5b_calls.errors.jsonl').exists()} | re-used sigma-4 calls {len(old)} | "
               f"invalid new {sum(choice(r['raw_output']) is None for r in new)} re-used {sum(choice(r['raw_output']) is None for r in old)}")
    assert len(new) == 1200 and set(ids) == expected and len(old) == 600
    d = {}
    for r in new + old:
        d.setdefault((r["source_id"], r["factor"]), {"language": r["language"]})[r["order"]] = choice(r["raw_output"])
    for (sid, fac), v in d.items():
        ab, ba = v["AB"], v["BA"]          # AB: A = baseline; BA: A = blurred
        cat = ("parse_failure" if ab is None or ba is None else "baseline_consistent" if (ab, ba) == ("A", "B")
               else "changed_consistent" if (ab, ba) == ("B", "A") else "order_discordant")
        recs.append({"model": mk, "source_id": sid, "language": v["language"], "level": fac, "ab_choice": ab, "ba_choice": ba, "category": cat,
                     "both_A": int((ab, ba) == ("A", "A")), "both_B": int((ab, ba) == ("B", "B"))})
pl = pd.DataFrame(recs); pl.to_csv(out / "pair_level.csv", index=False)
pl[pl.category == "parse_failure"].to_csv(out / "exclusions.csv", index=False)
assert pl.groupby(["model", "level"]).size().eq(300).all()
clus = stats.snippet_clusters(); rows, diffs = [], []
for mk, name in MODELS.items():
    W, val = {}, {}
    for l in LANGS:
        src = sorted(pl[(pl.model == mk) & (pl.language == l)].source_id.unique()); assert len(src) == 100
        W[l] = stats.cluster_weights(clus[src].to_numpy(), np.random.default_rng(stats.SEED))
        for lev in LEVELS:
            g = pl[(pl.model == mk) & (pl.language == l) & (pl.level == lev)].set_index("source_id").loc[src]
            for c in CATS: val[(l, lev, c)] = (g.category == c).astype(float).to_numpy()
            val[(l, lev, "net")] = val[(l, lev, "baseline_consistent")] - val[(l, lev, "changed_consistent")]
            val[(l, lev, "both_A")] = g.both_A.to_numpy(float); val[(l, lev, "both_B")] = g.both_B.to_numpy(float)
    est = lambda lev, c: (np.mean([val[(l, lev, c)].mean() for l in LANGS]), np.mean([stats.wmean(val[(l, lev, c)], W[l]) for l in LANGS], axis=0))
    for lev in LEVELS:
        g = pl[(pl.model == mk) & (pl.level == lev)]
        row = {"model": name, "level": lev, "n": len(g), **{c + "_n": int((g.category == c).sum()) for c in CATS},
               "discordant_A_both_n": int(g.both_A.sum()), "discordant_B_both_n": int(g.both_B.sum())}
        for c, nm in (("baseline_consistent", "original_preferred_pct"), ("changed_consistent", "blurred_preferred_pct"),
                      ("order_discordant", "order_discordant_pct"), ("parse_failure", "parse_failure_pct"), ("net", "net_baseline_preference_pp")):
            pt, bt = est(lev, c); lo, hi = stats.ci(bt); row.update({nm: 100 * pt, nm + "_lo": 100 * lo, nm + "_hi": 100 * hi})
        rows.append(row)
        for l in LANGS:
            gl = g[g.language == l]
            rows.append({"model": name, "level": lev, "language": l, "n": len(gl), **{c + "_n": int((gl.category == c).sum()) for c in CATS}})
    ps = {}
    for hi_, lo_ in (("gaussian_sigma_2", "gaussian_sigma_1"), ("gaussian_sigma_4", "gaussian_sigma_2"), ("gaussian_sigma_4", "gaussian_sigma_1")):
        for c, nm in (("net", "net_baseline_preference_pp"), ("baseline_consistent", "original_preferred_pct"),
                      ("order_discordant", "order_discordant_pct"), ("parse_failure", "parse_failure_pct")):
            (p1, b1), (p0, b0) = est(hi_, c), est(lo_, c); lo, hi = stats.ci(b1 - b0)
            r = {"model": name, "contrast": f"{hi_[-7:]} - {lo_[-7:]}", "measure": nm, "diff_pp": 100 * (p1 - p0), "lo": 100 * lo, "hi": 100 * hi,
                 "bootstrap_p": stats.boot_p(b1 - b0)}
            if c == "net": ps[len(diffs)] = r["bootstrap_p"]
            diffs.append(r)
    for i, p in stats.holm(ps).items(): diffs[i]["holm_p_within_model"] = p
S = pd.DataFrame(rows); S["language"] = S["language"].fillna("equal_weight_mean"); S.to_csv(out / "summary.csv", index=False)
D = pd.DataFrame(diffs); D.to_csv(out / "level_differences.csv", index=False)
fd = S[S.language == "equal_weight_mean"][["model", "level"] + [c for c in S.columns if c.endswith(("_pct", "_pp", "_lo", "_hi"))]]
fd.insert(2, "sigma_pixels", fd.level.str[-1].astype(int)); fd.to_csv(out / "figure_data.csv", index=False)
(out / "figure_data_README.txt").write_text("x = sigma_pixels (1, 2, 4); y = rate in % of the 300 sources (equal-weight mean over three languages, 100 sources each);\n"
    "columns *_lo / *_hi = 95% paired source-cluster bootstrap interval. sigma 4 is re-used from the E5 main run.\n")
pd.set_option("display.width", 250)
e = S[S.language == "equal_weight_mean"]
log.append(e[["model", "level", "n"] + [c + "_n" for c in CATS] + ["discordant_A_both_n", "discordant_B_both_n"]].to_string(index=False))
for nm in ("original_preferred_pct", "order_discordant_pct", "parse_failure_pct", "net_baseline_preference_pp"):
    log.append(e.assign(v=e[nm].round(1).astype(str) + " [" + e[nm + "_lo"].round(1).astype(str) + ", " + e[nm + "_hi"].round(1).astype(str) + "]")
               .pivot(index="level", columns="model", values="v").rename_axis(nm).to_string())
log.append(D.round(3).to_string(index=False))
print("\n".join(log)); (out / "validation.log").write_text("\n".join(log) + "\nE5B_OK\n")
