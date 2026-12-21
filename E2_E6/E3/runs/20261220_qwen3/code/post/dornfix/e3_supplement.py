#!/usr/bin/env python3
"""E3 supplement (CPU, read-only on raw data). Writes analysis_supplement/:
 1. logit_accuracy_contrasts.csv  route - image difference of the order-averaged-logit accuracy (descriptive, no Holm)
 2. forest_pairs.csv / forest_contrasts.csv  pair accuracy of the archived source-feature forest when its features come
    from the source or from each transcript (route - source)
 3. independent_recount.csv  K/N, V/N recounted from the raw responses with separate code, compared with analysis_plus
Bootstrap: snippet-cluster pair weights, seed 20261216, 10,000 replicates, equal-weight language mean.
dornfix copy (2026-12-19): reads analysis_plus$DORNFIX_SUFFIX/, writes analysis_supplement$DORNFIX_SUFFIX/ (no default);
the pair set is that of analysis_plus$DORNFIX_SUFFIX/pair_level.csv (raw rows of other pairs are skipped in the recount).
Optional: DORNFIX_FOREST_SUFFIX reads forest$X/ and forest_plus$X/ instead of the archived forest outputs (refit forest);
DORNFIX_OUT overrides the output folder (relative to the run folder)."""
import json, os, re, sys, collections
from pathlib import Path
import numpy as np, pandas as pd
RUN = Path(__file__).resolve().parents[3]   # dornfix: script lives in code/post/dornfix/
SFX = os.environ["DORNFIX_SUFFIX"]; assert SFX.startswith("_dornfix")   # dornfix: output suffix, no default
sys.path.insert(0, str(RUN.parents[2] / "common"))
import stats
FSFX = os.environ.get("DORNFIX_FOREST_SUFFIX", "")   # dornfix: "" = archived forest outputs
OUT = RUN / os.environ.get("DORNFIX_OUT", f"analysis_supplement{SFX}"); OUT.mkdir(exist_ok=True); LANGS = ["java", "python", "cuda"]; log = []
pl = pd.read_csv(RUN / f"analysis_plus{SFX}/pair_level.csv")
pairs = pl.drop_duplicates("pair").set_index("pair")[["language", "X", "Y", "human_preference"]]
clus = stats.snippet_clusters(); rng = np.random.default_rng(stats.SEED); idx, W = {}, {}
for l in LANGS:
    idx[l] = sorted(pairs.index[pairs.language == l])
    W[l] = stats.pair_weights(clus[pairs.X[idx[l]]].to_numpy(), clus[pairs.Y[idx[l]]].to_numpy(), rng)
log.append(f"pairs {len(pairs)} per language {[len(idx[l]) for l in LANGS]}")
def est(series):   # series indexed by pair -> point per language + mean, replicates
    pt = {l: float(series.reindex(idx[l]).mean()) for l in LANGS}
    bs = {l: stats.wmean(series.reindex(idx[l]).to_numpy(float), W[l]) for l in LANGS}
    pt["mean"] = float(np.mean([pt[l] for l in LANGS])); bs["mean"] = np.mean([bs[l] for l in LANGS], axis=0); return pt, bs
def contrast_rows(wide, ref, label):
    rows = []
    for ro in wide.columns:
        pt, bs = est(wide[ro]); lo, hi = {}, {}
        for k in pt:
            lo, hi = stats.ci(bs[k]); row = {"route": ro, "language": k, "measure": label, "value_pct": 100 * pt[k], "lo": 100 * lo, "hi": 100 * hi}
            if ro != ref:
                p0, b0 = est(wide[ref]); dl, dh = stats.ci(bs[k] - b0[k])
                row.update({f"diff_vs_{ref}_pp": 100 * (pt[k] - p0[k]), "diff_lo": 100 * dl, "diff_hi": 100 * dh, "p_boot": stats.boot_p(bs[k] - b0[k])})
            rows.append(row)
    return pd.DataFrame(rows)
# 1 ---------------------------------------------------------------- logit accuracy
lc = pl.groupby(["pair", "route"]).logit_correct.mean().unstack()
A = contrast_rows(lc, "image", "logit_accuracy_over_N"); A.to_csv(OUT / "logit_accuracy_contrasts.csv", index=False)
pd.set_option("display.width", 220)
log.append(f"== order-averaged-logit accuracy (all {len(pairs)} pairs; missing/tie = wrong), route - image, descriptive ==")   # dornfix: was the literal 900
log.append(A[A.language == "mean"].round(2).to_string(index=False))
# 2 ---------------------------------------------------------------- forest
fr = []
for d in ("forest", "forest_plus"):
    if (RUN / (d + FSFX) / "snippet_predictions.csv").exists():   # dornfix: forest folder suffix
        f = pd.read_csv(RUN / (d + FSFX) / "snippet_predictions.csv"); f["src"] = d; fr.append(f)
f = pd.concat(fr); f = f[~((f.src == "forest_plus") & (f.route == "source"))]
stab = f.groupby(["route", "variant", "snippet"]).predicted_score.agg(lambda v: v.max() - v.min()).max()
log.append(f"forest: largest difference of a snippet's score between repeats {stab:.2e}")
f1 = f[f.repeat == 1]; rows = {}
for (ro, va), g in f1.groupby(["route", "variant"]):
    sc = g.set_index("snippet").predicted_score
    dx = sc.reindex(pairs.X).to_numpy() - sc.reindex(pairs.Y).to_numpy()
    valid = ~np.isnan(dx) & (dx != 0)
    chosen = np.where(dx > 0, pairs.X, pairs.Y)
    rows[f"{ro}|{va}"] = pd.Series(np.where(valid, chosen == pairs.human_preference, False).astype(float), index=pairs.index)
    rows[f"valid:{ro}|{va}"] = pd.Series(valid.astype(float), index=pairs.index)
fw = pd.DataFrame(rows); fw.assign(language=pairs.language).to_csv(OUT / "forest_pairs.csv")
F = contrast_rows(fw[[c for c in fw if not c.startswith("valid:")]], "source|archived_call", "forest_pair_accuracy_over_N")
F["valid_pairs"] = F.route.map(lambda r: int(fw["valid:" + r].sum())); F.to_csv(OUT / "forest_contrasts.csv", index=False)
log.append(f"== source-feature forest, pair accuracy over all {len(pairs)} pairs (invalid = wrong), route - source ==")   # dornfix: was the literal 900
log.append(F[F.language == "mean"].round(2).to_string(index=False))
ft = pd.concat([pd.read_csv(RUN / (d + FSFX) / "timing.csv").assign(src=d) for d in ("forest", "forest_plus") if (RUN / (d + FSFX) / "timing.csv").exists()])
ft = ft[ft.variant == "archived_call"].groupby("route")[["features_median_s", "predict_median_s"]].mean()
log.append("forest seconds per snippet (median, mean over repeats); a pair needs two snippets:\n" + ft.round(4).to_string())
# 3 ---------------------------------------------------------------- independent recount of the VLM routes
PAT = re.compile(r"FINAL_VERDICT: ([AB])"); cnt = collections.defaultdict(lambda: collections.Counter())
for line in open(RUN / "derived_plus/pair_calls.jsonl"):
    r = json.loads(line)
    if r["pair"] not in pairs.index: continue   # dornfix: pair not in the label file / analysis pair set
    key = (r["route"], r["repeat"], r["language"]); cnt[key]["N"] += 1
    if not r.get("judgeable", True) or not r.get("AB") or not r.get("BA"): continue
    a, b = (PAT.fullmatch(r[o]["raw_output"].strip()) for o in ("AB", "BA"))
    if not a or not b: continue
    ca = r["X"] if a.group(1) == "A" else r["Y"]; cb = r["Y"] if b.group(1) == "A" else r["X"]
    if ca != cb: continue
    cnt[key]["V"] += 1; cnt[key]["K"] += int(ca == pairs.human_preference[r["pair"]])
rec = pd.DataFrame([{"route": k[0], "repeat": k[1], "language": k[2], **v} for k, v in cnt.items()]).fillna(0)
ref = pl.groupby(["route", "repeat", "language"]).agg(N=("pair", "size"), V=("accepted", "sum"), K=("K", "sum")).reset_index()
m = rec.merge(ref, on=["route", "repeat", "language"], suffixes=("", "_analysis"), how="outer")
m.to_csv(OUT / "independent_recount.csv", index=False)
dev = int(max((m[c] - m[c + "_analysis"]).abs().max() for c in "NVK"))
log.append(f"independent recount: {len(m)} route x repeat x language cells, largest count difference to analysis_plus{SFX}: {dev}")
log.append("SUPPLEMENT_OK" if dev == 0 and not m.isna().any().any() else "SUPPLEMENT_MISMATCH")
print("\n".join(log)); (OUT / "validation.log").write_text("\n".join(log) + "\n")
