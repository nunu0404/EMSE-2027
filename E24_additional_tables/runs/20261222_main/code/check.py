#!/usr/bin/env python3
"""Second count of the three tables from the raw files: standard library and numpy only, own verdict patterns, own source groups, another bootstrap seed. Prints E24_CHECK_OK."""
import csv, json, re, sys
from pathlib import Path
import numpy as np
RUN = Path(__file__).resolve().parents[1]; R = RUN.parents[2]; A = RUN / "analysis"; L = ["java", "python", "cuda"]; KEY = {"Qwen2.5-VL-7B": "qwen", "Qwen3-VL-8B": "qwen3", "Gemma-3-12B": "gemma", "Gemma4-12B": "gemma4", "InternVL3.5-8B": "internvl3_5"}
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig"))); js = lambda p: map(json.loads, open(p)); bad = 0
PAT = {"last-verdict": lambda t: (re.findall(r"FINAL_VERDICT:\s*([AB])\b", t) or [None])[-1], "single-line": lambda t: (lambda m: m and m.group(1))(re.fullmatch(r"FINAL_VERDICT: ([AB])", t.strip()))}
def accepted(rows, how):
    """unordered pair of snippets -> chosen snippet, or None"""
    c = {}
    for r in rows: a, b = r["snippet_first"], r["snippet_second"]; v = PAT[how](r["raw_output"]); d = c.setdefault(frozenset((a, b)), {}); assert a not in d; d[a] = {"A": a, "B": b}.get(v)
    assert all(len(d) == 2 for d in c.values()); return {k: x if x is not None and x == y else None for k, d in c.items() for x, y in [d.values()]}
grp, no = {}, {}
for r in rd(R / "labels_dorn_corrected/snippets_552_with_human_ratings.csv"): grp[r["rq0_id"]] = no.setdefault((r["language"], " ".join(r["raw_code"].split())), len(no))
# layout_matched_text.csv
lab = {r["protocol_pair_id"]: r for r in rd(R / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv")}; ids = sorted((r["protocol_pair_id"] for r in rd(R / "E15_supplement/runs/20261221_main/inputs/pilot883.csv")), key=lambda p: (L.index(lab[p]["language"]), p))
sets = [frozenset((lab[p]["snippet_i"], lab[p]["snippet_j"])) for p in ids]; gold = [lab[p]["human_preference"] for p in ids]; lang = np.array([lab[p]["language"] for p in ids]); rng = np.random.default_rng(777); W = []
for l in L:
    ix = np.flatnonzero(lang == l); g = np.array([[grp[lab[ids[k]]["snippet_i"]], grp[lab[ids[k]]["snippet_j"]]] for k in ix]); u, inv = np.unique(g, return_inverse=True); inv = inv.reshape(g.shape); c = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), 10000).astype(float); W.append((ix, c[:, inv[:, 0]] * np.where(inv[:, 0] == inv[:, 1], 1, c[:, inv[:, 1]])))
raw = {}
for n, k in KEY.items():
    t = list(js(R / f"E21_text_layout/runs/20261222_main/raw/{k}.jsonl")); want = set(sets); e = lambda a: [r for o in ("AB", "BA") for r in js(R / f"E1_text_vs_image/results/raw/{k}/{a}_{o}.jsonl") if frozenset((r["snippet_first"], r["snippet_second"])) in want]
    raw[n] = {"text, image layout": [r for r in t if r["condition"] == "TM"], "text, E1 layout (24 GB)": [r for r in t if r["condition"] == "T0"], "text, E1 layout (48 GB)": e("text"), "image": e("image")}
dev = n = 0
for r in rd(A / "layout_matched_text.csv"):
    x, y = ([t[s] for s in sets] for t in (accepted(raw[r["model"]][r[c]], r["parser"]) for c in ("first", "second"))); p, q = np.array([v is not None for v in x]), np.array([v is not None for v in y]); ch = np.array([a != b for a, b in zip(x, y)])
    bad += [int(v.sum()) for v in (ch, ch & p & q, p & q, ~p & q, p & ~q, ~p & ~q)] != [int(r[c]) for c in ("changed", "reversed", "accepted_in_both", "deferred_only_in_first", "deferred_only_in_second", "deferred_in_both")]
    for what, u, v in (("deferral", ~p, ~q), ("yield", np.array([a == g for a, g in zip(x, gold)]), np.array([a == g for a, g in zip(y, gold)]))):
        d = v * 1. - u; e = {"mean": np.mean([d[lang == l].mean() for l in L]), "pooled": d.mean()}; b = {"mean": np.mean([(w @ d[i]) / w.sum(1) for i, w in W], 0), "pooled": sum(w @ d[i] for i, w in W) / sum(w.sum(1) for _, w in W)}
        for s in e: bad += abs(100 * e[s] - float(r[f"{what}_diff_{s}"])) > 6e-5; lo, hi = np.percentile(100 * b[s], [2.5, 97.5]); dev = max(dev, abs(lo - float(r[f"{what}_lo_{s}"])), abs(hi - float(r[f"{what}_hi_{s}"]))); n += 1
print("layout_matched_text: differences recounted", n, "| largest difference of an interval end with another seed %.2f points" % dev, "| errors so far", bad)
# forest_judge_overlap.csv
P = sorted(lab, key=lambda p: (sorted(L).index(lab[p]["language"]), p)); f = {r["protocol_pair_id"]: abs(float(r["forest_score_i"]) - float(r["forest_score_j"])) for r in rd(R / "RQ3a_source_forest/runs/20261222_main/analysis/pair_predictions.csv")}; m = {}
for x in ("pair_level_5model_battery_45000.csv", "pair_level_3model_extension_27000.csv"):
    for r in rd(R / "original_archive/results/rq1_viability/pair_level" / x): c = r.get("content_margin") or r.get("content_margin_c"); m[r["model_key"], r["pair_id"]] = (r["valid"].strip().lower() in ("true", "1", "1.0"), abs(float(c)) if c and c != "nan" else -1.0)
tot = {}
for r in rd(A / "forest_judge_overlap.csv"):
    if r["language"] == "all": got = tot[r["judge"]]
    else:
        k = KEY[r["judge"]]; q = [p for p in P if lab[p]["language"] == r["language"]]; acc = {p for p in q if m[k, p][0]}; top = lambda key: set(sorted(q, key=lambda p: (-key(p), p))[:len(acc)]); T = top(f.get)
        got = [len(q), len(acc), len(T & acc), len(T & top(lambda p: m[k, p][1])), len(acc) ** 2 / len(q)]; tot[r["judge"]] = [a + b for a, b in zip(tot.get(r["judge"], [0] * 5), got)]
    bad += any(abs(a - float(r[c])) > .0501 for a, c in zip(got, ("pairs", "decided", "forest_and_order_check", "forest_and_largest_margins", "expected_if_independent")))
print("forest_judge_overlap recounted | errors so far", bad)
# prompt_wording.csv
lab2 = [r for r in rd(R / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv")]; arch = R / "original_archive/results/rq2_reliability"; src = {"Qwen2.5-VL-7B": ("qwen25vl7b", arch / "raw_inference/grid/raw/Qwen__Qwen2.5-VL-7B-Instruct__image_only__promptB__seed42__full_20260721.jsonl"), "Gemma4-12B": ("gemma4", arch / "reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl")}
calls = {(n, p): [r for r in js(a) if r["condition"] == "monokai_dark__fs20__wrap80__lnon"] if p == "P0" else [r for l in L for r in js(R / f"results/prompt_variants/raw_calls/{k}/{p}_{l}.jsonl")] for n, (k, a) in src.items() for p in ("P0", "P1", "P2", "P3")}; memo = {}
for r in rd(A / "prompt_wording.csv"):
    k = (r["model"], r["prompt"], r["parser"]); c = memo.setdefault(k, None) or accepted(calls[k[:2]], k[2]); memo[k] = c; v = []
    for l in L: q = [x for x in lab2 if x["language"] == l]; g = [c[frozenset((x["snippet_i"], x["snippet_j"]))] for x in q]; v.append((len(q), sum(a is not None for a in g), sum(a == x["human_preference"] for a, x in zip(g, q))))
    if r["language"] in L: v = [v[L.index(r["language"])]]
    bad += [sum(x[i] for x in v) for i in range(3)] != [int(r[c]) for c in ("pairs", "accepted", "correct")] or abs(np.mean([100 - 100 * a / n for n, a, _ in v]) - float(r["deferral_pct"])) > 6e-5 or abs(np.mean([100 * x / n for n, _, x in v]) - float(r["yield_pct"])) > 6e-5
print("prompt_wording recounted | errors", bad); print("E24_CHECK_OK" if not bad else "E24_CHECK_FAIL"); sys.exit(bool(bad))
