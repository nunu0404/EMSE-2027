#!/usr/bin/env python3
"""Sensitivity: primary contrast (image re-run - text rejection, pp) under the strict one-line parser,
with the same snippet-cluster bootstrap design as the main analysis (seed 20261216, 10,000 replicates).
dornfix copy (2026-12-19): raw JSONL from results/; design (pairs, language, clusters) from paired.csv in
results_dornfix_original/ or results_dornfix/ (chosen by LABEL_DIR); output written there."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../.."))  # package root
import json, csv, re, sys, os
import numpy as np
from pathlib import Path
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import stats
RAW = Path(_REPRO_ROOT + "/E1_text_vs_image/results")
LABEL_DIR = Path(os.environ["LABEL_DIR"]).resolve()
_LBL = Path(_REPRO_ROOT + "/labels_dorn_corrected")
R = {_LBL / "original": RAW.parent / "results_dornfix_original", _LBL: RAW.parent / "results_dornfix"}[LABEL_DIR]
LANGS = ["java", "python", "cuda"]
des = {}
for r in csv.DictReader(open(R / "paired.csv")):
    if r["scope"] == "full" and r["model_key"] == "qwen":
        des[r["protocol_pair_id"]] = (r["language"], int(r["cluster_i"]), int(r["cluster_j"]))
ids = {l: sorted(k for k, v in des.items() if v[0] == l) for l in LANGS}
rng = np.random.default_rng(stats.SEED)
W = {l: stats.pair_weights(np.array([des[k][1] for k in ids[l]]), np.array([des[k][2] for k in ids[l]]), rng) for l in LANGS}
V = re.compile(r"FINAL_VERDICT: ([AB])")
def rejected(model, stem):
    d = {}
    for o in ("AB", "BA"):
        for l in open(RAW / f"raw/{model}/{stem}_{o}.jsonl"):
            r = json.loads(l); m = V.fullmatch(r["raw_output"].strip())
            d.setdefault(r["protocol_pair_id"], {})[o] = None if not m else (r["snippet_first"] if m.group(1) == "A" else r["snippet_second"])
    return {k: float(not (v["AB"] is not None and v["AB"] == v["BA"])) for k, v in d.items()}
rows, pv = [], {}
for m in ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]:
    t, i = rejected(m, "text"), rejected(m, "image")
    pt, bs = [], []
    for l in LANGS:
        d = np.array([i[k] - t[k] for k in ids[l]])
        pt.append(d.mean()); bs.append(stats.wmean(d, W[l]))
    b = np.mean(bs, axis=0); lo, hi = stats.ci(b); pv[m] = stats.boot_p(b)
    rows.append([m, 100 * np.mean(pt), 100 * lo, 100 * hi, pv[m]])
h = stats.holm(pv)
with open(R / "verification/strict_parser_sensitivity.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model_key", "image_rerun_minus_text_rejection_pp", "ci95_lo", "ci95_hi", "bootstrap_p", "holm_p"])
    for r in rows:
        w.writerow([r[0]] + [round(x, 4) for x in r[1:]] + [round(h[r[0]], 4)]); print(r[0], [round(x, 4) for x in r[1:]], round(h[r[0]], 4))
