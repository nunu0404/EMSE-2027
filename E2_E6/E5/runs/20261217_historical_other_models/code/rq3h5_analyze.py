#!/usr/bin/env python3
"""Historical RQ3 contrasts, five models, one setup (48 GB slice, same runner).  Reported only as historical contrasts
in which code corruption is confounded with rendering (see protocol.md).  Strict parser; lenient counts alongside."""
import csv, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2] / "common"))
import stats
PKG = stats.PKG
MODELS = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B", "internvl3_5": "InternVL3.5-8B"}
V = re.compile(r"FINAL_VERDICT: ([AB])"); VL = re.compile(r"FINAL_VERDICT\s*:\s*([AB])")
out = RUN / "analysis"; out.mkdir(exist_ok=True)
con = {r["contrast_id"]: r for r in csv.DictReader(open(PKG / "data/rq3_variants/rq3_contrast_manifest.csv"))}
calls = {json.loads(l)["call_id"] for l in open(RUN.parent / "20261217_gemma4_historical/calls/e5h_calls.jsonl")}
log, recs, val = [], [], []


def strict(t):
    m = V.fullmatch(t.strip()); return m.group(1) if m else None


def lenient(t):
    m = VL.findall(t); return m[-1] if m else None


raws = {}
for mk in MODELS:
    rows = [json.loads(l) for l in open(RUN / f"raw/{mk}__e5h_calls.jsonl")]
    ids = [r["call_id"] for r in rows]; raws[mk] = {r["call_id"]: r["raw_output"] for r in rows}
    val.append({"model": mk, "calls": len(rows), "duplicates": len(ids) - len(set(ids)), "missing": len(calls - set(ids)),
                "unexpected": len(set(ids) - calls), "error_log": (RUN / f"raw/{mk}__e5h_calls.errors.jsonl").exists(),
                "strict_invalid": sum(strict(r["raw_output"]) is None for r in rows),
                "lenient_invalid": sum(lenient(r["raw_output"]) is None for r in rows),
                "gpu": sorted({str(r.get("session_id")) for r in rows})[:1]})
    assert val[-1]["duplicates"] == 0 and val[-1]["missing"] == 0 and val[-1]["unexpected"] == 0
    for parser, fn in (("strict", strict), ("lenient", lenient)):
        d = {}
        for r in rows:
            cid, order = r["call_id"].split("|"); d.setdefault(cid, {})[order] = fn(r["raw_output"])
        for cid, v in d.items():
            c = con[cid]; a, b = v["AB"], v["BA"]
            if a is None or b is None: cat = "parse_failure"
            else:
                ca = c["variant_i"] if a == "A" else c["variant_j"]; cb = c["variant_j"] if b == "A" else c["variant_i"]
                cat = "order_discordant" if ca != cb else ("target_consistent" if ca == c["preference_target_variant"] else "other_consistent")
            recs.append({"model": mk, "parser": parser, "contrast_id": cid, "base_id": c["base_id"], "source_id": c["rq0_id"],
                         "language": c["language"], "contrast_type": c["contrast_type"], "variants": c["variant_i"] + " vs " + c["variant_j"],
                         "target": c["preference_target_variant"], "ab_choice": a, "ba_choice": b, "category": cat})
pl = pd.DataFrame(recs); pl.to_csv(out / "pair_level.csv", index=False)
pl[(pl.parser == "strict") & (pl.category == "parse_failure")].to_csv(out / "exclusions.csv", index=False)
bases = sorted(pl.base_id.unique()); lang_of = pl.drop_duplicates("base_id").set_index("base_id").language
W = {l: stats.cluster_weights(np.array([b for b in bases if lang_of[b] == l]), np.random.default_rng(stats.SEED)) for l in ["java", "python", "cuda"]}
summ = []
for (parser, mk, ct, name), g in pl.groupby(["parser", "model", "contrast_type", "variants"], sort=False):
    n = len(g); row = {"parser": parser, "model": MODELS[mk], "contrast_type": ct, "variants": name, "language": "all", "n": n}
    for c in ["target_consistent", "other_consistent", "order_discordant", "parse_failure"]:
        row[c] = int((g.category == c).sum()); row[c + "_pct"] = 100 * row[c] / n
    pts, bs = [], []
    for l in ["java", "python", "cuda"]:
        s = g[g.language == l].set_index("base_id"); order = [b for b in bases if lang_of[b] == l]
        v = ((s.category == "target_consistent").astype(float) - (s.category == "other_consistent").astype(float)).reindex(order).to_numpy()
        t = (s.category == "target_consistent").astype(float).reindex(order).to_numpy()
        pts.append((np.nanmean(v), np.nanmean(t))); bs.append((stats.wmean(v, W[l]), stats.wmean(t, W[l])))
    for k, nm in ((0, "net_target_preference_pp"), (1, "target_consistent_eqw_pct")):
        lo, hi = stats.ci(np.mean([b[k] for b in bs], axis=0))
        row[nm] = 100 * np.mean([p[k] for p in pts]); row[nm + "_lo"] = 100 * lo; row[nm + "_hi"] = 100 * hi
    summ.append(row)
sm = pd.DataFrame(summ); sm.to_csv(out / "summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
log.append(pd.DataFrame(val).to_string(index=False))
# replication checks (not mixed into the table)
g24 = RUN.parent / "20261217_gemma4_historical/raw/gemma4__e5h_calls.jsonl"
if g24.exists():
    o = {json.loads(l)["call_id"]: json.loads(l)["raw_output"] for l in open(g24)}
    log.append(f"Gemma4 48 GB vs 24 GB slice: identical raw outputs {sum(raws['gemma4'][k] == o[k] for k in o)}/{len(o)}")
arc = PKG / "results/rq3_content_vs_appearance/raw_inference/raw/Qwen__Qwen2.5-VL-7B-Instruct__image_only__promptB__seed42__full_20260721.jsonl"
o = {}
for l in open(arc):
    r = json.loads(l); o[f"{r['contrast_id']}|{r['order']}"] = r["parsed_choice"]
log.append(f"Qwen2.5-VL this run vs archived RQ3 calls: same parsed verdict {sum(lenient(raws['qwen'][k]) == o[k] for k in o)}/{len(o)}")
for mk in ("qwen", "gemma4"):
    main = {}
    for l in open(RUN.parent / f"20261216_main/raw/{mk}__e5_calls.jsonl"):
        r = json.loads(l); sid, fac, order = r["call_id"].split("|")
        if fac == "composite": main[(sid, order)] = r["raw_output"]
    same = tot = 0
    for cid, c in con.items():
        if c["contrast_type"] == "visual_only_gold":
            for o_ in ("AB", "BA"):
                tot += 1; same += main[(c["rq0_id"], o_)] == raws[mk][f"{cid}|{o_}"]
    log.append(f"{mk}: visual_only_gold vs E5 main composite factor (same images, same device class): identical raw outputs {same}/{tot}")
s = sm[sm.parser == "strict"]
log.append(s[["model", "variants", "n", "target_consistent", "other_consistent", "order_discordant", "parse_failure",
              "target_consistent_eqw_pct", "target_consistent_eqw_pct_lo", "target_consistent_eqw_pct_hi", "net_target_preference_pp"]].round(1).to_string(index=False))
print("\n".join(log)); (out / "validation.log").write_text("\n".join(log) + "\nRQ3H5_OK\n")
