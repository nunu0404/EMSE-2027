#!/usr/bin/env python3
"""Three tables from stored outputs. Definitions: ../README.md. Prints E24_TABLES_OK.
layout_matched_text.csv    deferral and yield of text and image requests on the 883 pairs of E21, with paired differences
forest_judge_overlap.csv   pairs that the source forest (RQ3a) and a judge would both decide
prompt_wording.csv         deferral under four prompt wordings on the 2,938 pairs, both parsers"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; OUT = RUN / "analysis"; LAB = EXP / "labels_dorn_corrected"
sys.path.insert(0, str(EXP / "E2_E6/common")); import stats as S
LANGS = ["java", "python", "cuda"]; NAME = {"qwen": "Qwen2.5-VL-7B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B"}
STRICT = {"FINAL_VERDICT: A": "A", "FINAL_VERDICT: B": "B"}; cl = S.snippet_clusters()


def read(*files): return [json.loads(l) for f in files for l in open(f)]
def ordered(d): return pd.concat([d[d.language == l].sort_values("protocol_pair_id") for l in LANGS]).reset_index(drop=True)


def outcomes(calls, pairs, parser, pid):
    """the snippet chosen in both orders, or 'D' = deferred, for each pair"""
    c = {}
    for r in calls:
        v = STRICT.get(str(r["raw_output"]).strip()) if parser == "single-line" else r["parsed_choice"]; k = (r[pid], r["order"]); assert k not in c, k
        c[k] = (r["snippet_first"], r["snippet_second"], {"A": r["snippet_first"], "B": r["snippet_second"]}.get(v))
    out = []
    for q in pairs.itertuples():
        a, b = c[q.protocol_pair_id, "AB"], c[q.protocol_pair_id, "BA"]; assert {a[0], a[1]} == {q.snippet_i, q.snippet_j} and (a[0], a[1]) == (b[1], b[0])
        out.append(a[2] if a[2] is not None and a[2] == b[2] else "D")
    return np.array(out, object)


def layout():
    lab = pd.read_csv(LAB / "rq1_pairs_9000_seed42.csv").set_index("protocol_pair_id"); K = pd.read_csv(EXP / "E15_supplement/runs/20261221_main/inputs/pilot883.csv", encoding="utf-8-sig")
    K = ordered(lab.loc[K.protocol_pair_id].reset_index()); gold = K.human_preference.to_numpy(object); assert len(K) == 883; J = [(K.language == l).to_numpy() for l in LANGS]; ids = set(K.protocol_pair_id)
    W = [S.pair_weights(cl[K.snippet_i[j]].to_numpy(), cl[K.snippet_j[j]].to_numpy(), np.random.default_rng(20261222)) for j in J]; rows = []
    for m, name in NAME.items():
        new = read(EXP / f"E21_text_layout/runs/20261222_main/raw/{m}.jsonl"); e1 = EXP / f"E1_text_vs_image/results/raw/{m}"
        arms = {"text, image layout": [r for r in new if r["condition"] == "TM"], "text, E1 layout (24 GB)": [r for r in new if r["condition"] == "T0"], "text, E1 layout (48 GB)": read(e1 / "text_AB.jsonl", e1 / "text_BA.jsonl"), "image": read(e1 / "image_AB.jsonl", e1 / "image_BA.jsonl")}
        for parser in ("single-line", "last-verdict"):
            o = {k: outcomes([r for r in v if r["protocol_pair_id"] in ids], K, parser, "protocol_pair_id") for k, v in arms.items()}
            for x, y in (("text, image layout", "image"), ("text, E1 layout (24 GB)", "image"), ("text, E1 layout (48 GB)", "image"), ("text, E1 layout (24 GB)", "text, image layout")):
                a, b = o[x], o[y]; p, q = a != "D", b != "D"
                r = dict(model=name, parser=parser, first=x, second=y, n_pairs=883, changed=int((a != b).sum()), reversed=int((p & q & (a != b)).sum()), accepted_in_both=int((p & q).sum()), deferred_only_in_first=int((~p & q).sum()), deferred_only_in_second=int((p & ~q).sum()), deferred_in_both=int((~p & ~q).sum()))
                for what, u, v in (("deferral", ~p, ~q), ("yield", a == gold, b == gold)):
                    d = v.astype(float) - u; mean = np.mean([(w @ d[j]) / w.sum(1) for w, j in zip(W, J)], axis=0); pooled = sum(w @ d[j] for w, j in zip(W, J)) / sum(w.sum(1) for w in W)
                    for s, f in (("mean", lambda z: 100 * np.mean([z[j].mean() for j in J])), ("pooled", lambda z: 100 * z.mean())):
                        lo, hi = np.percentile(100 * (mean if s == "mean" else pooled), [2.5, 97.5]); r.update({f"{what}_first_{s}": f(u), f"{what}_second_{s}": f(v), f"{what}_diff_{s}": f(d), f"{what}_lo_{s}": lo, f"{what}_hi_{s}": hi})
                rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "layout_matched_text.csv", index=False, float_format="%.4f", lineterminator="\n")


def overlap():
    R = EXP / "RQ3a_source_forest/runs/20261222_main"; sys.path.insert(0, str(R / "code")); import forest as F, analyze as N
    pairs = F.pair_table(); p = pd.read_csv(R / "analysis/pair_predictions.csv").set_index("protocol_pair_id").loc[pairs.protocol_pair_id]; conf = (p.forest_score_i - p.forest_score_j).abs().to_numpy(); judge = N.judge_rows(pairs); rows = []
    for k, name in N.JUDGES.items():
        for l in LANGS:
            i = np.flatnonzero(pairs.language == l); acc = judge[k]["accepted"][i]; n = int(acc.sum()); top = N.ranked(conf[i])[:n]; margin = N.ranked(judge[k]["conf"][i])[:n]
            rows.append(dict(judge=name, language=l, pairs=len(i), decided=n, forest_and_order_check=int(acc[top].sum()), forest_and_largest_margins=len(set(top) & set(margin)), expected_if_independent=n * n / len(i)))
    d = pd.DataFrame(rows); a = d.groupby("judge", sort=False)[list(d.columns[2:])].sum().reset_index(); a.insert(1, "language", "all"); pd.concat([d, a]).round(1).to_csv(OUT / "forest_judge_overlap.csv", index=False, lineterminator="\n")


def wording():
    sp = importlib.util.spec_from_file_location("pv", EXP / "E14_cpu_reanalyses/runs/20261220_main/code/analyze_prompt_variants.py"); V = importlib.util.module_from_spec(sp); sp.loader.exec_module(V)
    P = ordered(pd.read_csv(LAB / "rq2_pairs_3000_seed42.csv")); assert len(P) == 2938; keep = set(P.protocol_pair_id); gold = P.human_preference.to_numpy(object); rows = []
    for key, (name, archive) in V.MODELS.items():
        base = [r for r in read(archive) if r["condition"] == V.CONDITION and r["pair_id"] in keep]
        for parser in ("last-verdict", "single-line"):
            for pid in ("P0", "P1", "P2", "P3"):
                o = outcomes(base if pid == "P0" else [r for l in LANGS for r in read(EXP / f"results/prompt_variants/raw_calls/{key}/{pid}_{l}.jsonl") if r["pair_id"] in keep], P, parser, "pair_id"); one = []
                for l in LANGS: j = (P.language == l).to_numpy(); one.append(dict(model=name, parser=parser, prompt=pid, language=l, pairs=int(j.sum()), accepted=int((o[j] != "D").sum()), correct=int((o[j] == gold[j]).sum())))
                for r in one: r["deferral_pct"] = 100 * (1 - r["accepted"] / r["pairs"]); r["yield_pct"] = 100 * r["correct"] / r["pairs"]
                rows += one + [dict(model=name, parser=parser, prompt=pid, language="language_mean", **{c: sum(r[c] for r in one) for c in ("pairs", "accepted", "correct")}, **{c: np.mean([r[c] for r in one]) for c in ("deferral_pct", "yield_pct")})]
    pd.DataFrame(rows).to_csv(OUT / "prompt_wording.csv", index=False, float_format="%.4f", lineterminator="\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for f in (layout, overlap, wording): f(); print(f.__name__, "written")
    print("E24_TABLES_OK")
