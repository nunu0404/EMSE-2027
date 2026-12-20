#!/usr/bin/env python3
"""Independent point-estimate check for E8 part A (csv module only; tie handling by explicit group walk)."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, collections
from pathlib import Path
PKG = Path(_REPRO_ROOT + "/original_archive"); RUN = Path(__file__).resolve().parents[1]
BEST = {"java": "multilayer_perceptron", "python": "voting_lr_nb_rf", "cuda": "svr"}
NAMES = {"gemma4": "Gemma4-12B", "qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
T = lambda v: str(v).strip().lower() in ("true", "1")
lang = {r["protocol_pair_id"]: r["language"] for r in csv.DictReader(open(PKG / "data/pairs/rq1_pairs_9000_seed42.csv"))}


def topk(items, k):          # items: (confidence, correct); expected accuracy of the k most confident
    g = collections.defaultdict(list)
    for c, ok in items: g[c].append(ok)
    left, tot = k, 0.0
    for c in sorted(g, reverse=True):
        take = min(left, len(g[c])); tot += take * sum(g[c]) / len(g[c]); left -= take
        if left <= 0: break
    return tot / k


base = collections.defaultdict(list)
for r in csv.DictReader(open(PKG / "data/features_and_baseline_predictions/java/ml_replication/canonical_pairwise_predictions.csv")):
    l = r["language"].lower()
    if r["model"] == BEST[l]:
        base[l].append((abs(float(r["predicted_score_i"]) - float(r["predicted_score_j"])), T(r["is_correct"])))
ref = {(r["judge"], r["language"]): float(r["diff_pp"]) for r in csv.DictReader(open(RUN / "analysis/matched_coverage_contrasts.csv"))
       if r["contrast"] == "b_minus_c" and r["is_reference_best"] == "True" and r["language"] != "equal_weight_mean"}
out, worst = [], 0
for f in ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv"):
    d = collections.defaultdict(list); V = collections.Counter()
    for r in csv.DictReader(open(PKG / "results/rq1_viability/pair_level" / f)):
        if r["model_key"] in NAMES:
            k = (NAMES[r["model_key"]], lang[r["pair_id"]])
            m = r.get("content_margin", r.get("content_margin_c"))
            d[k].append((abs(float(m)) if m not in ("", None) else -1.0, T(r["debiased_correct"]))); V[k] += T(r["valid"])
    for k in sorted(d):
        v = 100 * (topk(d[k], V[k]) - topk(base[k[1]], V[k])); dev = abs(v - ref[k]); worst = max(worst, dev)
        out.append(f"{k[0]:15s} {k[1]:6s} V={V[k]:4d} diff={v:+.3f} pipeline={ref[k]:+.3f} dev={dev:.2e}")
out.append(f"max deviation (pp): {worst:.2e}")
print("\n".join(out)); (RUN / "report/independent_check.log").write_text("\n".join(out) + "\n")
