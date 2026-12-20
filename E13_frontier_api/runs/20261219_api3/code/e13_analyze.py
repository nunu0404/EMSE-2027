#!/usr/bin/env python3
"""E13 analysis (frozen with the protocol, before any API call).

  e13_analyze.py --raw DIR --out DIR [--models opus55 haiku55 sol62] [--parser strict|lenient]
                 [--open qwen gemma4 ...] [--reps N] [--pilot]

Estimands (definitions shared with E1 / E2 / E7; see protocol.md "Analysis"):
  per condition and language: S (share of pairs not accepted: a verdict missing in either order counts as not
  accepted), parse-failure share, discordance, conditional accuracy K, yield E;
  image - source: dS, dE, dK (base vs source);
  position and label effect (E2 cells from base + labelswap, complete cases; worst/best bounds);
  fixed-order flip rates base->blur4, base->wrap60, base->repeat; excess flips (blur4 - repeat, wrap60 - repeat).
Intervals: snippet-cluster bootstrap (E2_E6/common/stats.py: pair_weights, seed 20261216, 10,000 replicates,
one weight matrix per language shared by all estimands of a model), 95 % percentile; language summary =
equal-weight mean of java / python / cuda. Holm over the 5 primary tests within each model (strict parser,
equal-weight mean; computed for both parsers, the lenient parser is primary since Amendment 1):
dS image-source, position effect, label effect, excess flip blur4, excess flip wrap60.
--open adds the same estimands for open models on the same 883 pairs (descriptive; E2 P0 run for
base/source/labelswap; E7 five-model grid run for base/blur4/wrap60; 'repeat' = E2 base vs E7 grid base).
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
EXP = Path(_REPRO_ROOT + "")
sys.path.insert(0, str(EXP / "E2_E6/common"))
import stats as S  # noqa: E402

CALLS = RUN / "calls/e13_calls.jsonl"
GOLD = EXP / "labels_dorn_corrected/E2_scoring_ONLY.csv"
LANGS = ["java", "python", "cuda"]
CONDS = ["base", "source", "labelswap", "blur4", "wrap60", "repeat"]
API_MODELS = ["opus55", "haiku55", "sol62"]
NAMES = {"opus55": "Claude Opus 5.5", "haiku55": "Claude Haiku 5.5", "sol62": "GPT-6.2 Sol",
         "qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma-4-12B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B",
         "internvl3_5": "InternVL3.5-8B"}
E2RAW = EXP / "E2_E6/E2/runs/20261217_p0_unchanged/raw"
GRIDRAW = {"qwen": EXP / "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/raw_qwen",
           "gemma4": EXP / "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/raw_gemma4",
           "gemma": EXP / "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/raw_gemma",
           "internvl3_5": EXP / "E7_rq2_fullgrid_gemma4/runs/20261217_other_models/raw_internvl3_5",
           "qwen3": EXP / "E7_rq2_fullgrid_gemma4/runs/20261219_qwen3_24gb/raw"}
GRIDFILES = {"gbase": "c07__monokai_dark__fs20__wrap80__lnon", "blur4": "c16__gaussian_sigma_4",
             "wrap60": "c08__monokai_dark__fs20__wrap60__lnon"}
# Amendment 1 (2026-12-19, after the pilot format counts, before the main run): lenient parser primary
PRIMARY_PARSER = "lenient"
PRIMARY = ["dS_image_minus_source", "position_effect", "label_effect", "excess_flip_blur4", "excess_flip_wrap60"]
# cells of E2 (o, l): o = XY (X shown first) / YX; l = label printed before X
POS = np.array([+0.5, +0.5, -0.5, -0.5])
LAB = np.array([+0.5, -0.5, +0.5, -0.5])


# ------------------------------------------------------------------ design
def load_design(pilot: bool = False) -> pd.DataFrame:
    rows = {}
    for line in open(CALLS):
        c = json.loads(line)
        m = c["meta"]
        if m["order"] == "AB" and m["condition"] == "base":
            rows[m["pair"]] = {"pair": m["pair"], "language": m["language"], "X": m["first"], "Y": m["second"]}
    d = pd.DataFrame(rows.values())
    gold = pd.read_csv(GOLD).rename(columns={"protocol_pair_id": "pair"})
    d = d.merge(gold[["pair", "human_preference", "difficulty"]], on="pair", validate="one_to_one")
    assert len(d) == 883 and ((d.human_preference == d.X) | (d.human_preference == d.Y)).all()
    if pilot:
        fr = json.loads((RUN / "calls/frozen.json").read_text())
        d = d[d.pair.isin(fr["pilot_pairs"])]
    cl = S.snippet_clusters()
    d["cX"], d["cY"] = d.X.map(cl).to_numpy(), d.Y.map(cl).to_numpy()
    return d.sort_values("pair").reset_index(drop=True)


def weights(design: pd.DataFrame, reps: int) -> dict:
    W = {}
    for lang in LANGS:
        dl = design[design.language == lang]
        if len(dl):
            W[lang] = S.pair_weights(dl.cX.to_numpy(), dl.cY.to_numpy(), np.random.default_rng(S.SEED), reps)
    return W


# ------------------------------------------------------------------ loaders -> {cond: DataFrame(pair, order, snip)}
def _frame(rows, col):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if df.duplicated(["pair", "order"]).any():
        raise RuntimeError("duplicate (pair, order)")
    return df[["pair", "order", col]].rename(columns={col: "snip"})


def load_api(raw_dir: Path, key: str, parser: str):
    path = raw_dir / f"{key}.jsonl"
    if not path.exists():
        return None, None
    rows = [json.loads(x) for x in open(path)]
    col = "strict_snippet" if parser == "strict" else "lenient_snippet"
    out = {c: _frame([r for r in rows if r["condition"] == c], col) for c in CONDS}
    df = pd.DataFrame(rows)
    err_p = raw_dir / f"{key}.errors.jsonl"
    errs = [json.loads(x) for x in open(err_p)] if err_p.exists() else []
    rejected = {e["call_id"] for e in errs if e.get("kind") == "request_rejected"} - set(df.call_id)
    u = pd.json_normalize(df.usage)
    val = {"model": key, "responses": len(df), "duplicate_call_ids": int(df.call_id.duplicated().sum()),
           "rejected_without_response": len(rejected),
           "response_models": sorted(df.response_model.dropna().unique().tolist()),
           "refusals": int(df.refusal.sum()), "empty_output": int((df.raw_output.fillna("").str.strip() == "").sum()),
           "truncated": int(df.stop_reason.astype(str).str.contains("max_tokens|max_output_tokens").sum()),
           "strict_invalid": int(df.strict_choice.isna().sum()), "lenient_invalid": int(df.lenient_choice.isna().sum()),
           "strict_invalid_but_lenient_valid": int((df.strict_choice.isna() & df.lenient_choice.notna()).sum()),
           "retried_calls": int((df.attempts > 1).sum()),
           "input_tokens": int(u.get("input_tokens", pd.Series(dtype=float)).fillna(0).sum()),
           "output_tokens": int(u.get("output_tokens", pd.Series(dtype=float)).fillna(0).sum()),
           "output_tokens_median": float(u.get("output_tokens", pd.Series([np.nan])).median()),
           "output_tokens_p95": float(u.get("output_tokens", pd.Series([np.nan])).quantile(0.95)),
           "cost_usd_list_price": round(float(df.cost_usd.sum()), 2),
           "latency_s_median": float(df.latency_s.median()),
           "stop_reasons": df.stop_reason.astype(str).value_counts().to_dict(),
           "per_condition_responses": df.condition.value_counts().to_dict()}
    return out, val


def load_open(model: str, parser: str, design: pd.DataFrame):
    col = "strict_choice" if parser == "strict" else "lenient_choice"
    p = E2RAW / f"{model}__e2_calls.jsonl"
    if not p.exists():
        return None, None
    keep = set(design.pair)
    e2 = {"base": [], "source": [], "labelswap": []}
    for line in open(p):
        r = json.loads(line)
        if r["pair"] not in keep:
            continue
        cond = "source" if r["route"] == "source" else ("base" if r["first_label"] == "A" else "labelswap")
        if r["route"] == "source" and r["first_label"] != "A":
            continue
        letter = r.get(col)
        snip = None if letter not in ("A", "B") else (r["first"] if letter == r["first_label"] else r["second"])
        e2[cond].append({"pair": r["pair"], "order": r["code_order"], "snip": snip})
    out = {c: _frame(v, "snip") for c, v in e2.items()}
    # E7 grid run: map presentations (first, second) to the E13 (pair, order)
    pres = {}
    for _, d in design.iterrows():
        pres[(d.X, d.Y)] = (d.pair, "AB")
        pres[(d.Y, d.X)] = (d.pair, "BA")
    gdir = GRIDRAW[model]
    complete = True
    for cond, stem in GRIDFILES.items():
        f = gdir / f"{model}__{stem}.jsonl"
        if not (gdir / f"done__{stem}.jsonl").exists() or not f.exists():
            complete = False
            out[cond] = None
            continue
        rows = []
        for line in open(f):
            r = json.loads(line)
            k = pres.get((r["snippet_first"], r["snippet_second"]))
            if k is None:
                continue
            letter = r.get(col)  # grid calls always print A before the first image
            snip = None if letter not in ("A", "B") else (r["snippet_first"] if letter == "A" else r["snippet_second"])
            rows.append({"pair": k[0], "order": k[1], "snip": snip})
        out[cond] = _frame(rows, "snip")
    return out, {"model": model, "grid_complete": complete}


# ------------------------------------------------------------------ estimands
def chosen(table, design):
    """(n, 2) object array of chosen snippets for AB, BA in design order; None = no verdict or no call."""
    n = len(design)
    res = np.full((n, 2), None, dtype=object)
    if table is None or table.empty:
        return res
    t = table.set_index(["pair", "order"]).snip
    for j, o in enumerate(("AB", "BA")):
        res[:, j] = [t.get((p, o)) for p in design.pair]
    res[pd.isna(res)] = None
    return res


def level_parts(ch, hp):
    ok = np.array([[v is not None for v in row] for row in ch])
    both = ok.all(axis=1)
    acc = both & (ch[:, 0] == ch[:, 1])
    cor = acc & (ch[:, 0] == hp)
    return {"n": np.ones(len(ch)), "acc": acc.astype(float), "cor": cor.astype(float),
            "pf": (~both).astype(float), "disc": (both & ~acc).astype(float)}


def level_metrics(parts, w=None):
    agg = (lambda v: v.sum()) if w is None else (lambda v: w @ v)
    n, acc, cor, pf, disc = (agg(parts[k]) for k in ("n", "acc", "cor", "pf", "disc"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"S": 100 * (1 - acc / n), "E": 100 * cor / n, "K": 100 * np.where(acc > 0, cor / acc, np.nan),
                "parse_failure": 100 * pf / n, "discordance": 100 * disc / n}


def flip_parts(ch_a, ch_b):
    num = np.zeros(len(ch_a)); den = np.zeros(len(ch_a))
    for o in (0, 1):
        both = np.array([a is not None and b is not None for a, b in zip(ch_a[:, o], ch_b[:, o])])
        den += both
        num += both & (ch_a[:, o] != ch_b[:, o])
    return num, den


def ratio(num, den, w=None):
    with np.errstate(invalid="ignore", divide="ignore"):
        if w is None:
            return 100 * num.sum() / den.sum() if den.sum() > 0 else np.nan
        d = w @ den
        return 100 * np.where(d > 0, (w @ num) / d, np.nan)


def cells_x(base, swap, X):
    """x (n, 4) for CELLS [(XY,A),(XY,B),(YX,A),(YX,B)]: 1 = X chosen, NaN = no verdict.
    base: AB -> (XY,A), BA -> (YX,B); labelswap: AB -> (XY,B), BA -> (YX,A)."""
    def xv(col):
        return np.array([np.nan if v is None else float(v == x) for v, x in zip(col, X)])
    return np.column_stack([xv(base[:, 0]), xv(swap[:, 0]), xv(swap[:, 1]), xv(base[:, 1])])


def analyse_model(name, conds, design, W, flip_ref, repeat_pair):
    """conds: {cond: table}; flip_ref: cond used as reference for blur4/wrap60 flips;
    repeat_pair: (cond_a, cond_b) for the repeat (noise) flip."""
    levels, contrasts = [], []
    store = {}  # (lang, estimand) -> (point, replicates)
    for lang in LANGS:
        dl = design[design.language == lang]
        if dl.empty:
            continue
        w = W[lang]
        hp = dl.human_preference.to_numpy(dtype=object)
        ch = {c: chosen(conds.get(c), dl) for c in conds}
        parts = {c: level_parts(ch[c], hp) for c in conds if conds.get(c) is not None}
        for c, pt in parts.items():
            point, boot = level_metrics(pt), level_metrics(pt, w)
            for m in point:
                store[(lang, f"{c}:{m}")] = (point[m], boot[m])
        if "base" in parts and "source" in parts:
            for m in ("S", "E", "K"):
                store[(lang, f"d{m}_image_minus_source")] = (
                    store[(lang, f"base:{m}")][0] - store[(lang, f"source:{m}")][0],
                    store[(lang, f"base:{m}")][1] - store[(lang, f"source:{m}")][1])
        if "base" in parts and "labelswap" in parts:
            x = cells_x(ch["base"], ch["labelswap"], dl.X.to_numpy(dtype=object))
            complete = ~np.isnan(x).any(axis=1)
            for nm, coef in (("position_effect", POS), ("label_effect", LAB)):
                v = np.where(complete, np.nan_to_num(x) @ coef, 0.0)
                cnt = complete.astype(float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    store[(lang, nm)] = (100 * v.sum() / cnt.sum() if cnt.sum() else np.nan,
                                         100 * np.where(w @ cnt > 0, (w @ v) / (w @ cnt), np.nan))
                lo_fill = np.where(coef > 0, 0.0, 1.0); hi_fill = np.where(coef > 0, 1.0, 0.0)
                lo = (np.where(np.isnan(x), lo_fill, x) @ coef).mean() * 100
                hi = (np.where(np.isnan(x), hi_fill, x) @ coef).mean() * 100
                store[(lang, nm + "_bound_lo")] = (lo, None)
                store[(lang, nm + "_bound_hi")] = (hi, None)
            store[(lang, "position_label_complete_pairs")] = (float(complete.sum()), None)
        flips = {}
        for tgt in ("blur4", "wrap60"):
            if conds.get(flip_ref) is not None and conds.get(tgt) is not None:
                flips[tgt] = flip_parts(ch[flip_ref], ch[tgt])
        a, b = repeat_pair
        if conds.get(a) is not None and conds.get(b) is not None:
            flips["repeat"] = flip_parts(ch[a], ch[b])
        for k, (num, den) in flips.items():
            store[(lang, f"flip_{k}")] = (ratio(num, den), ratio(num, den, w))
            store[(lang, f"flip_{k}_denominator")] = (float(den.sum()), None)
        for k in ("blur4", "wrap60"):
            if k in flips and "repeat" in flips:
                store[(lang, f"excess_flip_{k}")] = (store[(lang, f"flip_{k}")][0] - store[(lang, "flip_repeat")][0],
                                                     store[(lang, f"flip_{k}")][1] - store[(lang, "flip_repeat")][1])
        store[(lang, "n_pairs")] = (float(len(dl)), None)
    # equal-weight mean over the languages present
    present = [l for l in LANGS if (l, "n_pairs") in store]
    ests = sorted({e for (l, e) in store})
    for e in ests:
        if not all((l, e) in store for l in present):
            continue
        pts = [store[(l, e)][0] for l in present]
        bts = [store[(l, e)][1] for l in present]
        if e.endswith("denominator") or e in ("n_pairs", "position_label_complete_pairs"):
            store[("all", e)] = (float(np.nansum(pts)), None)
        elif all(b is not None for b in bts):
            store[("all", e)] = (float(np.mean(pts)), np.mean(bts, axis=0))
        else:
            store[("all", e)] = (float(np.mean(pts)), None)
    rows = []
    for (lang, e), (pt, bt) in store.items():
        r = {"model": name, "language": lang if lang != "all" else "equal_weight_mean", "estimand": e,
             "estimate": pt}
        if bt is not None:
            r["ci95_lo"], r["ci95_hi"] = S.ci(bt)
            if not e.split(":")[0] in CONDS and not e.startswith("flip_"):
                r["bootstrap_p"] = S.boot_p(bt)
        rows.append(r)
    return pd.DataFrame(rows)


def run_all(models, loader, design, W, parser, kind):
    frames, vals = [], []
    for m in models:
        conds, val = loader(m)
        if conds is None:
            continue
        if kind == "api":
            df = analyse_model(m, conds, design, W, "base", ("base", "repeat"))
        else:
            open_conds = {"base": conds["base"], "source": conds["source"], "labelswap": conds["labelswap"],
                          "gbase": conds.get("gbase"), "blur4": conds.get("blur4"), "wrap60": conds.get("wrap60")}
            df = analyse_model(m, open_conds, design, W, "gbase", ("base", "gbase"))
        df.insert(1, "kind", kind)
        df.insert(2, "parser", parser)
        frames.append(df)
        vals.append(val)
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), vals


def add_holm(df):
    df["holm_p_primary"] = np.nan
    for (m, parser), g in df.groupby(["model", "parser"]):
        sel = g[(g.language == "equal_weight_mean") & g.estimand.isin(PRIMARY) & g.bootstrap_p.notna()]
        if len(sel) == len(PRIMARY):
            hp = S.holm(dict(zip(sel.index, sel.bootstrap_p)))
            for i, v in hp.items():
                df.loc[i, "holm_p_primary"] = v
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="*", default=API_MODELS)
    ap.add_argument("--open", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=S.B)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    design = load_design(args.pilot)
    W = weights(design, args.reps)
    allf, allv = [], []
    for parser in ("strict", "lenient"):
        f, v = run_all(args.models, lambda m: load_api(args.raw, m, parser), design, W, parser, "api")
        allf.append(f); allv += [dict(x, parser=parser) for x in v if x]
        if args.open:
            f2, v2 = run_all(args.open, lambda m: load_open(m, parser, design), design, W, parser, "open")
            allf.append(f2); allv += [dict(x, parser=parser) for x in v2 if x]
    res = pd.concat([f for f in allf if not f.empty], ignore_index=True)
    if "bootstrap_p" not in res:
        res["bootstrap_p"] = np.nan
    res = add_holm(res)
    res.to_csv(args.out / "estimates.csv", index=False)
    (args.out / "validation.json").write_text(json.dumps(allv, indent=1, default=str) + "\n")
    res["primary_parser"] = res.parser == PRIMARY_PARSER
    res.to_csv(args.out / "estimates.csv", index=False)
    with open(args.out / "summary.txt", "w") as f:
        for parser in (PRIMARY_PARSER, "strict" if PRIMARY_PARSER == "lenient" else "lenient"):
            key = res[(res.language == "equal_weight_mean") & (res.parser == parser) &
                      res.estimand.isin(PRIMARY + ["base:S", "base:E", "base:K", "source:S", "source:E",
                                                   "base:parse_failure", "source:parse_failure", "dE_image_minus_source",
                                                   "flip_blur4", "flip_wrap60", "flip_repeat"])]
            piv = key.assign(txt=key.apply(lambda r: f"{r.estimate:.2f}" + (f" [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]"
                                                                            if pd.notna(r.get("ci95_lo")) else ""), axis=1))
            role = "PRIMARY (Amendment 1)" if parser == PRIMARY_PARSER else "sensitivity / format compliance"
            f.write(f"#### {parser} parser — {role}; design pairs: {len(design)}; reps {args.reps}; "
                    f"equal-weight language mean\n\n")
            for m, g in piv.groupby("model", sort=False):
                f.write(f"== {m} ({NAMES.get(m, m)})\n")
                for _, r in g.iterrows():
                    hp = f"  holm p={r.holm_p_primary:.4f}" if pd.notna(r.holm_p_primary) else ""
                    f.write(f"  {r.estimand:28s} {r.txt}{hp}\n")
            f.write("\n")
    print(open(args.out / "summary.txt").read())
    print("E13_ANALYZE_OK")


if __name__ == "__main__":
    main()
