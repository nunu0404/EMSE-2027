#!/usr/bin/env python3
"""Analysis of the Gemma4 historical RQ3 contrasts (historical contrast only; see protocol.md)."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import csv, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2] / "common"))
import stats
PKG = Path(_REPRO_ROOT + "/original_archive")
V = re.compile(r"FINAL_VERDICT: ([AB])")
out = RUN / "analysis"; out.mkdir(exist_ok=True)
con = {r["contrast_id"]: r for r in csv.DictReader(open(PKG / "data/rq3_variants/rq3_contrast_manifest.csv"))}
calls = {json.loads(l)["call_id"] for l in open(RUN / "calls/e5h_calls.jsonl")}
rows = [json.loads(l) for l in open(RUN / "raw/gemma4__e5h_calls.jsonl")]
ids = [r["call_id"] for r in rows]
log = [f"calls {len(rows)}; duplicates {len(ids) - len(set(ids))}; missing {len(calls - set(ids))}; unexpected {len(set(ids) - calls)}",
       f"error log present: {(RUN / 'raw/gemma4__e5h_calls.errors.jsonl').exists()}"]
d = {}
for r in rows:
    cid, order = r["call_id"].split("|")
    m = V.fullmatch(r["raw_output"].strip())
    d.setdefault(cid, {})[order] = (m.group(1) if m else None, r["raw_output"])
recs = []
for cid, v in d.items():
    c = con[cid]
    a, b = v.get("AB", (None, None))[0], v.get("BA", (None, None))[0]
    if len(v) < 2: cat = "incomplete"
    elif a is None or b is None: cat = "parse_failure"
    else:
        ca = c["variant_i"] if a == "A" else c["variant_j"]
        cb = c["variant_j"] if b == "A" else c["variant_i"]
        cat = "order_discordant" if ca != cb else ("target_consistent" if ca == c["preference_target_variant"] else "other_consistent")
    recs.append({"contrast_id": cid, "base_id": c["base_id"], "source_id": c["rq0_id"], "language": c["language"],
                 "contrast_type": c["contrast_type"], "variant_i": c["variant_i"], "variant_j": c["variant_j"],
                 "target": c["preference_target_variant"], "ab_choice": a, "ba_choice": b, "category": cat,
                 "ab_raw": v.get("AB", (None, ""))[1], "ba_raw": v.get("BA", (None, ""))[1]})
pl = pd.DataFrame(recs); pl.to_csv(out / "pair_level.csv", index=False)
pl[pl.category.isin(["parse_failure", "incomplete"])].to_csv(out / "exclusions.csv", index=False)
pl["name"] = pl.variant_i + " vs " + pl.variant_j
rng = np.random.default_rng(stats.SEED)
bases = sorted(pl.base_id.unique()); lang_of = pl.drop_duplicates("base_id").set_index("base_id").language
W = {l: stats.cluster_weights(np.array([b for b in bases if lang_of[b] == l]), rng) for l in ["java", "python", "cuda"]}
summ = []
for (ct, name), g in pl.groupby(["contrast_type", "name"], sort=False):
    for lang in ["java", "python", "cuda", "all"]:
        s = g if lang == "all" else g[g.language == lang]
        s = s[s.category != "incomplete"]; n = len(s)
        row = {"model": "gemma4", "contrast_type": ct, "variants": name, "language": lang, "n_completed": n}
        for c in ["target_consistent", "other_consistent", "order_discordant", "parse_failure"]:
            row[c] = int((s.category == c).sum()); row[c + "_pct"] = 100 * row[c] / n if n else np.nan
        row["net_target_preference_pp"] = 100 * (row["target_consistent"] - row["other_consistent"]) / n if n else np.nan
        summ.append(row)
    pts, bs = [], []
    for l in ["java", "python", "cuda"]:
        s = g[(g.language == l) & (g.category != "incomplete")].set_index("base_id")
        order = [b for b in bases if lang_of[b] == l]
        v = ((s.category == "target_consistent").astype(float) - (s.category == "other_consistent").astype(float)).reindex(order).to_numpy()
        pts.append(np.nanmean(v)); bs.append(stats.wmean(v, W[l]))
    lo, hi = stats.ci(np.mean(bs, axis=0))
    summ.append({"model": "gemma4", "contrast_type": ct, "variants": name, "language": "equal_weight_mean",
                 "net_target_preference_pp": 100 * np.mean(pts), "ci95_lo": 100 * lo, "ci95_hi": 100 * hi})
sm = pd.DataFrame(summ); sm.to_csv(out / "summary.csv", index=False)
# consistency check with the E5 main-run composite factor (same image pairs, 48 GB slice)
mp = RUN.parents[0] / "20261216_main/raw/gemma4__e5_calls.jsonl"
if mp.exists():
    main = {}
    for l in open(mp):
        r = json.loads(l); sid, fac, order = r["call_id"].split("|")
        if fac == "composite": main[(sid, order)] = r["raw_output"]
    g = pl[pl.contrast_type == "visual_only_gold"]
    same = sum((main.get((r.source_id, "AB")) == r.ab_raw) + (main.get((r.source_id, "BA")) == r.ba_raw) for r in g.itertuples())
    log.append(f"visual_only_gold vs E5 main composite (48 GB): identical raw outputs {same}/{2 * len(g)}")
log.append(sm[sm.language == "all"][["contrast_type", "variants", "n_completed", "target_consistent", "other_consistent",
                                      "order_discordant", "parse_failure", "net_target_preference_pp"]].round(2).to_string(index=False))
log.append(sm[sm.language == "equal_weight_mean"][["contrast_type", "variants", "net_target_preference_pp", "ci95_lo", "ci95_hi"]].round(2).to_string(index=False))
print("\n".join(log)); (out / "validation.log").write_text("\n".join(log) + "\n")
