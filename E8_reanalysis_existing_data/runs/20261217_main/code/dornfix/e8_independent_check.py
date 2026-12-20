#!/usr/bin/env python3
"""Independent point-estimate check for E8 part A (csv module only; tie handling by explicit group walk).
dornfix copy: pairs and human preference from $LABEL_DIR; judge and baseline correctness re-derived here from the
stored margins / scores (snippet-id comparison); Java baseline scores from $JAVA_BASELINE; reads analysis$OUT_SUFFIX/."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import csv, collections, os
from pathlib import Path
PKG = Path(_REPRO_ROOT + "/original_archive"); RUN = Path(__file__).resolve().parents[2]
LABEL_DIR = Path(os.environ["LABEL_DIR"]); OUT_SUFFIX = os.environ["OUT_SUFFIX"]; JAVA_BASELINE = os.environ["JAVA_BASELINE"]
assert OUT_SUFFIX in ("_dornfix", "_dornfix_original") and JAVA_BASELINE in ("package", "refit_corrected")
REFIT = Path(_REPRO_ROOT + "/results/dorn_java_realign/tables/baselines_java_pair_level_corrected.csv")
BEST = {"java": "multilayer_perceptron", "python": "voting_lr_nb_rf", "cuda": "svr"}
NAMES = {"gemma4": "Gemma4-12B", "qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
T = lambda v: str(v).strip().lower() in ("true", "1")
P = {r["protocol_pair_id"]: r for r in csv.DictReader(open(LABEL_DIR / "rq1_pairs_9000_seed42.csv"))}
lang = {k: r["language"] for k, r in P.items()}


def pick(si, sj, i, j):      # snippet preferred by a signed comparison; None for a tie / missing value
    return i if si > sj else j if sj > si else None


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
    if l == "java" and JAVA_BASELINE == "refit_corrected":
        continue
    if r["model"] == BEST[l] and r["protocol_pair_id"] in P:
        p = P[r["protocol_pair_id"]]; si, sj = float(r["predicted_score_i"]), float(r["predicted_score_j"])
        base[l].append((abs(si - sj), pick(si, sj, p["snippet_i"], p["snippet_j"]) == p["human_preference"]))
if JAVA_BASELINE == "refit_corrected":
    for r in csv.DictReader(open(REFIT)):
        if r["model"] == BEST["java"] and r["protocol_pair_id"] in P:
            p = P[r["protocol_pair_id"]]; si, sj = float(r["score_i"]), float(r["score_j"])
            base["java"].append((abs(si - sj), pick(si, sj, p["snippet_i"], p["snippet_j"]) == p["human_preference"]))
for l in BEST:
    assert len(base[l]) == sum(v == l for v in lang.values()), l
ref = {(r["judge"], r["language"]): float(r["diff_pp"]) for r in csv.DictReader(open(RUN / ("analysis" + OUT_SUFFIX) / "matched_coverage_contrasts.csv"))
       if r["contrast"] == "b_minus_c" and r["is_reference_best"] == "True" and r["language"] != "equal_weight_mean"}
out, worst = [], 0
for f in ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv"):
    d = collections.defaultdict(list); V = collections.Counter()
    for r in csv.DictReader(open(PKG / "results/rq1_viability/pair_level" / f)):
        if r["model_key"] in NAMES and r["pair_id"] in P:
            k = (NAMES[r["model_key"]], lang[r["pair_id"]])
            m = r.get("content_margin", r.get("content_margin_c"))
            p = P[r["pair_id"]]
            ok = m not in ("", None) and pick(float(m), 0.0, p["snippet_i"], p["snippet_j"]) == p["human_preference"]
            d[k].append((abs(float(m)) if m not in ("", None) else -1.0, ok)); V[k] += T(r["valid"])
    for k in sorted(d):
        v = 100 * (topk(d[k], V[k]) - topk(base[k[1]], V[k])); dev = abs(v - ref[k]); worst = max(worst, dev)
        out.append(f"{k[0]:15s} {k[1]:6s} V={V[k]:4d} diff={v:+.3f} pipeline={ref[k]:+.3f} dev={dev:.2e}")
out.append(f"max deviation (pp): {worst:.2e}")
print("\n".join(out)); (RUN / ("report" + OUT_SUFFIX)).mkdir(exist_ok=True)
(RUN / ("report" + OUT_SUFFIX) / "independent_check.log").write_text("\n".join(out) + "\n")
assert worst < 1e-9, worst
