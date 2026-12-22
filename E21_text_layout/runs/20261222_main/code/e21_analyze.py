"""E21 analysis: see protocol.md. usage: e21_analyze.py [--test]  (--test: stored T0 stands in for TM; writes nothing)"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT); R = EXP / "E21_text_layout/runs/20261222_main"; TEST = "--test" in sys.argv
sys.path.insert(0, str(EXP / "E2_E6/common")); import stats as S  # noqa: E402
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B", "internvl3_5": "InternVL3.5-8B"}
LANGS = ["java", "python", "cuda"]
P = pd.read_csv(EXP / "E15_supplement/runs/20261221_main/inputs/pilot883.csv", encoding="utf-8-sig")
lab = pd.read_csv(EXP / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv")
lab["k"] = [(l, *sorted((a, b))) for l, a, b in zip(lab.language, lab.snippet_i, lab.snippet_j)]; gold = lab.set_index("k").human_preference; assert gold.index.is_unique
P["gold"] = [gold[(l, *sorted((a, b)))] for l, a, b in zip(P.language, P.snippet_i, P.snippet_j)]
P = pd.concat([P[P.language == l].sort_values("protocol_pair_id") for l in LANGS]).reset_index(drop=True); pid = P.protocol_pair_id.tolist(); lang = P.language.to_numpy()
cl = S.snippet_clusters(); W = np.vstack([np.ones(883), np.concatenate([S.pair_weights(cl[f.snippet_i].to_numpy(), cl[f.snippet_j].to_numpy(), np.random.default_rng(20261222), 10000) for f in (P[P.language == l] for l in LANGS)], axis=1)])
E1 = EXP / "E1_text_vs_image/results/raw"
def verdict(r, parser):
    t = r["raw_output"].strip()
    if parser == "strict": v = {"FINAL_VERDICT: A": "A", "FINAL_VERDICT: B": "B"}.get(t)
    else: v = r["parsed_choice"]
    return {"A": r["snippet_first"], "B": r["snippet_second"]}.get(v)
def load(m, cond):
    if cond in ("TM", "T0d") and not TEST: rows = [r for r in map(json.loads, open(R / f"raw/{m}.jsonl")) if r["condition"] == cond[:2]]
    else:
        arm = "image" if cond == "I" else "text"; rows = [json.loads(l) for o in ("AB", "BA") for l in open(E1 / m / f"{arm}_{o}.jsonl")]
    d = {(r["protocol_pair_id"], r["order"]): r for r in rows if r["protocol_pair_id"] in set(pid)}; assert len(d) == 1766, (m, cond, len(d))
    for q in P.itertuples():
        assert (d[q.protocol_pair_id, "AB"]["snippet_first"], d[q.protocol_pair_id, "AB"]["snippet_second"]) == (q.snippet_i, q.snippet_j) == (d[q.protocol_pair_id, "BA"]["snippet_second"], d[q.protocol_pair_id, "BA"]["snippet_first"])
    return d
out, cond_rows = [], []
def share(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    with np.errstate(all="ignore"):
        pool = (W @ num) / (W @ den); lew = np.mean([(W[:, lang == l] @ num[lang == l]) / (W[:, lang == l] @ den[lang == l]) for l in LANGS], axis=0)
    return 100 * pool, 100 * lew
def put(store, x, **k):
    for scope, v in zip(("pooled", "language_mean"), x):
        lo, hi = np.nanpercentile(v[1:], [2.5, 97.5]); store.append(dict(**k, scope=scope, point=v[0], lo=lo, hi=hi))
one = np.ones(883)
for m, nm in NAMES.items():
    if not TEST and not (R / f"raw/{m}.manifest.json").exists(): print("NOT READY", m); continue
    D = {c: load(m, c) for c in ("T0", "T0d", "TM", "I")}
    for parser in ("strict", "lenient"):
        ab = {c: np.array([verdict(D[c][p, "AB"], parser) for p in pid], object) for c in D}; ba = {c: np.array([verdict(D[c][p, "BA"], parser) for p in pid], object) for c in D}
        acc = {c: np.array([a is not None and a == b for a, b in zip(ab[c], ba[c])]) for c in D}; o = {c: np.where(acc[c], ab[c], "deferred") for c in D}
        for c in D:
            ok = o[c] == P.gold.to_numpy(); fail = np.array([a is None for a in ab[c]]).sum() + np.array([a is None for a in ba[c]]).sum()
            for q, n, d in (("coverage", acc[c], one), ("conditional_accuracy", ok, acc[c]), ("overall_correct", ok, one)): put(cond_rows, share(n, d), model=nm, parser=parser, condition=c, quantity=q, n=int(n.sum()), of=int(d.sum()), calls_without_verdict=int(fail))
        ch = {}
        for a, b in (("TM", "I"), ("T0d", "I"), ("T0", "I"), ("T0d", "TM"), ("T0", "T0d")):
            x = o[a] != o[b]; both = acc[a] & acc[b]; ch[a, b] = share(x, one)
            put(out, ch[a, b], model=nm, parser=parser, contrast=f"{a} vs {b}", quantity="outcome changed", n=int(x.sum()), of=883)
            put(out, share(x & both, both), model=nm, parser=parser, contrast=f"{a} vs {b}", quantity="reversed among accepted in both", n=int((x & both).sum()), of=int(both.sum()))
            put(out, share(x & ~both, one), model=nm, parser=parser, contrast=f"{a} vs {b}", quantity="accepted in one only", n=int((x & ~both).sum()), of=883)
        for a, b, t in ((("TM", "I"), ("T0d", "I"), "(TM vs I) - (T0d vs I)"), (("TM", "I"), ("T0d", "TM"), "(TM vs I) - (T0d vs TM)")):
            put(out, tuple(u - v for u, v in zip(ch[a], ch[b])), model=nm, parser=parser, contrast=t, quantity="outcome changed", n=None, of=883)
A, C = pd.DataFrame(out), pd.DataFrame(cond_rows); pd.set_option("display.width", 230, "display.max_columns", 30, "display.max_rows", 200)
if not TEST: A.to_csv(R / "analysis/e21_outcome_changes.csv", index=False); C.to_csv(R / "analysis/e21_condition_metrics.csv", index=False)
for T, ix in ((A, ["quantity", "contrast"]), (C, ["quantity", "condition"])):
    for ps in ("strict", "lenient"):
        z = T[(T.parser == ps) & (T.scope == "pooled")].copy(); z["v"] = [f"{r.point:.1f} [{r.lo:.1f}, {r.hi:.1f}]" + (f" {r.n:.0f}/{r.of}" if pd.notna(r.n) and T is A and ps == "strict" else "") for r in z.itertuples()]
        print("\n##", ps); print(z.pivot(index=ix, columns="model", values="v")[[n for n in NAMES.values() if n in set(z.model)]])
print("E21_ANALYSIS_OK models", A.model.nunique(), "TEST" if TEST else "")
