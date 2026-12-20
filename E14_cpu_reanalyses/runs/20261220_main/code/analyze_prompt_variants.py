#!/usr/bin/env python3
"""Aggregate prompt-variant results against archived P0; recomputed from raw calls every time.

Per model x language x prompt (manuscript Section 3.2):
  valid accuracy, effective accuracy E, strict-swap error S (parse failures count as invalid),
  accuracy with order averaging D (choice = sign of c = (m_AB - m_BA)/2; c = 0 or a missing margin is an error).
Contrasts vs P0 (Delta S, Delta E, Delta D): paired snippet-cluster bootstrap, 10,000 replicates, seed 42.
  Per language, snippets get multinomial weights; a pair's weight is w_i * w_j; P0 and the variant share the
  weights. One default_rng(42) draws Java, Python, CUDA weights in that order, each in a single size=10,000 draw,
  so a language's weights never depend on which cells exist. Pooled rows average the three languages with equal
  weight (independent language draws). Intervals are pointwise 95% percentile intervals.
Fixed-order flips vs P0: same pair, same order, selected snippet differs; pairs with a parse failure in either
  condition are excluded and counted. Reported for AB, BA and their median.

Usage: analyze_prompt_variants.py [--show MODEL:PROMPT:LANGUAGE]
"""

from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(_REPRO_ROOT + "")
X = Path(os.environ.get("PV_OUT", ROOT / "results/prompt_variants"))  # override only for tests
PAIRS_PATH = ROOT / "results/grounded_protocol_3lang_20260721/data/pairs_seed42_grounded.csv"
CONDITION = "monokai_dark__fs20__wrap80__lnon"
LANGUAGES = ["java", "python", "cuda"]
VARIANTS = ["P3", "P1", "P2"]
PROMPTS = ["P0"] + VARIANTS
MODELS = {
    "qwen25vl7b": ("Qwen2.5-VL-7B", ROOT / "original_archive/results/rq2_reliability/raw_inference/grid/raw/"
                   "Qwen__Qwen2.5-VL-7B-Instruct__image_only__promptB__seed42__full_20260721.jsonl"),
    "gemma4": ("Gemma4-12B", ROOT / "original_archive/results/rq2_reliability/reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl"),
}
B = 10_000
SEED = 42
VERDICT_RE = re.compile(r"FINAL[_\s-]*VERDICT\s*[:=]\s*(A|B)\b", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in path.open(encoding="utf-8") if l.strip()])


def load_calls() -> pd.DataFrame:
    frames = []
    for key, (label, base_path) in MODELS.items():
        base = read_jsonl(base_path)
        base = base[base.condition == CONDITION].assign(prompt_id="P0")
        frames.append(base.assign(model_key=key, model_label=label))
        for pid in VARIANTS:
            for lang in LANGUAGES:
                path = X / "raw_calls" / key / f"{pid}_{lang}.jsonl"
                if path.exists() and path.stat().st_size:
                    frames.append(read_jsonl(path).assign(model_key=key, model_label=label))
    calls = pd.concat(frames, ignore_index=True)
    sel = np.where(calls.parsed_choice == "A", calls.snippet_first,
                   np.where(calls.parsed_choice == "B", calls.snippet_second, None))
    calls["selected"] = sel
    calls["n_verdicts"] = calls.raw_output.fillna("").map(lambda s: len(VERDICT_RE.findall(s)))
    return calls


def pair_level(calls: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    cols = ["model_key", "prompt_id", "language", "pair_id"]
    keep = cols + ["selected", "margin", "parsed_choice", "n_verdicts", "gen_tokens"]
    ab = calls[calls.order == "AB"][keep]
    ba = calls[calls.order == "BA"][keep]
    pl = ab.merge(ba, on=cols, suffixes=("_ab", "_ba"), validate="one_to_one")
    meta = pairs.set_index("protocol_pair_id")[["snippet_i", "snippet_j", "human_preference"]]
    pl = pl.join(meta, on="pair_id")
    parsed = pl.selected_ab.notna() & pl.selected_ba.notna()
    pl["valid"] = parsed & (pl.selected_ab == pl.selected_ba)
    pl["correct_valid"] = pl.valid & (pl.selected_ab == pl.human_preference)
    pl["invalid"] = ~pl.valid
    c = (pl.margin_ab.astype(float) - pl.margin_ba.astype(float)) / 2
    pl["c"] = c
    d_choice = np.where(c > 0, pl.snippet_i, np.where(c < 0, pl.snippet_j, None))
    pl["d_correct"] = c.notna() & (c != 0) & (d_choice == pl.human_preference)
    pl["parse_fail_pair"] = ~parsed
    return pl


def complete_cells(pl: pd.DataFrame) -> pd.DataFrame:
    n = pl.groupby(["model_key", "prompt_id", "language"]).size().rename("n").reset_index()
    return n[n.n == 1000]


def bootstrap_weights(pairs: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    for lang in LANGUAGES:
        p = pairs[pairs.language == lang].sort_values("protocol_pair_id")
        snippets = sorted(set(p.snippet_i) | set(p.snippet_j))
        index = {s: k for k, s in enumerate(snippets)}
        w = rng.multinomial(len(snippets), np.full(len(snippets), 1 / len(snippets)), size=B).astype(float)
        pw = w[:, p.snippet_i.map(index).to_numpy()] * w[:, p.snippet_j.map(index).to_numpy()]
        out[lang] = (p.protocol_pair_id.to_numpy(), pw, pw.sum(axis=1), len(snippets))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", default=None, help="MODEL:PROMPT:LANGUAGE, print that cell's rows")
    args = ap.parse_args()

    pairs = pd.read_csv(PAIRS_PATH)
    calls = load_calls()
    pl = pair_level(calls, pairs)
    cells = complete_cells(pl)
    done = set(map(tuple, cells[["model_key", "prompt_id", "language"]].to_numpy()))
    weights = bootstrap_weights(pairs)

    # ------------------------------------------------ cell metrics
    rows = []
    for (mk, pid, lang), g in pl.groupby(["model_key", "prompt_id", "language"]):
        if (mk, pid, lang) not in done:
            continue
        cg = calls[(calls.model_key == mk) & (calls.prompt_id == pid) & (calls.language == lang)]
        rows.append({
            "model_key": mk, "model": MODELS[mk][0], "prompt_id": pid, "language": lang, "n_pairs": len(g),
            "n_calls": len(cg), "valid_pairs": int(g.valid.sum()),
            "valid_accuracy": 100 * g.correct_valid.sum() / g.valid.sum() if g.valid.sum() else np.nan,
            "effective_accuracy": 100 * g.correct_valid.mean(), "swap_error": 100 * g.invalid.mean(),
            "order_avg_accuracy": 100 * g.d_correct.mean(),
            "swap_conflict": 100 * (g.invalid & ~g.parse_fail_pair).mean(),
            "swap_parse_fail": 100 * g.parse_fail_pair.mean(),
            "parse_fail_calls": int(cg.parsed_choice.isna().sum()), "parse_fail_pairs": int(g.parse_fail_pair.sum()),
            "c_zero_pairs": int((g.c == 0).sum()), "c_missing_pairs": int(g.c.isna().sum()),
            "multi_verdict_calls": int((cg.n_verdicts >= 2).sum()),
            "max_token_calls": int((cg.gen_tokens >= 24).sum()),
        })
    cm = pd.DataFrame(rows)
    pooled = []
    for (mk, pid), g in cm.groupby(["model_key", "prompt_id"]):
        if set(g.language) == set(LANGUAGES):
            rec = {"model_key": mk, "model": MODELS[mk][0], "prompt_id": pid, "language": "pooled",
                   "n_pairs": int(g.n_pairs.sum()), "n_calls": int(g.n_calls.sum()), "valid_pairs": int(g.valid_pairs.sum())}
            for m in ["valid_accuracy", "effective_accuracy", "swap_error", "order_avg_accuracy", "swap_conflict", "swap_parse_fail"]:
                rec[m] = g[m].mean()
            for m in ["parse_fail_calls", "parse_fail_pairs", "c_zero_pairs", "c_missing_pairs",
                      "multi_verdict_calls", "max_token_calls"]:
                rec[m] = int(g[m].sum())
            pooled.append(rec)
    cm = pd.concat([cm, pd.DataFrame(pooled)], ignore_index=True)

    # ------------------------------------------------ paired contrasts vs P0
    metric_cols = {"swap_error": "invalid", "effective_accuracy": "correct_valid", "order_avg_accuracy": "d_correct"}
    con_rows, reps = [], {}
    for mk in MODELS:
        for pid in VARIANTS:
            for lang in LANGUAGES:
                if (mk, pid, lang) not in done or (mk, "P0", lang) not in done:
                    continue
                ids, pw, pw_sum, _ = weights[lang]
                v = pl[(pl.model_key == mk) & (pl.prompt_id == pid) & (pl.language == lang)].set_index("pair_id").loc[ids]
                z = pl[(pl.model_key == mk) & (pl.prompt_id == "P0") & (pl.language == lang)].set_index("pair_id").loc[ids]
                for metric, col in metric_cols.items():
                    diff = v[col].to_numpy(float) - z[col].to_numpy(float)
                    rep = 100 * (pw @ diff) / pw_sum
                    reps[(mk, pid, lang, metric)] = rep
                    lo, hi = np.percentile(rep, [2.5, 97.5])
                    con_rows.append({"model_key": mk, "model": MODELS[mk][0], "prompt_id": pid, "language": lang,
                                     "metric": metric, "delta_pp": 100 * diff.mean(), "ci_low": lo, "ci_high": hi})
            if all((mk, pid, lang) in done for lang in LANGUAGES):
                for metric in metric_cols:
                    rep = np.mean([reps[(mk, pid, lang, metric)] for lang in LANGUAGES], axis=0)
                    point = np.mean([r["delta_pp"] for r in con_rows if r["model_key"] == mk and r["prompt_id"] == pid
                                     and r["metric"] == metric and r["language"] in LANGUAGES])
                    lo, hi = np.percentile(rep, [2.5, 97.5])
                    con_rows.append({"model_key": mk, "model": MODELS[mk][0], "prompt_id": pid, "language": "pooled",
                                     "metric": metric, "delta_pp": point, "ci_low": lo, "ci_high": hi})
    con = pd.DataFrame(con_rows, columns=["model_key", "model", "prompt_id", "language", "metric", "delta_pp", "ci_low", "ci_high"])

    # ------------------------------------------------ fixed-order flips vs P0
    flip_rows = []
    for mk in MODELS:
        for pid in VARIANTS:
            for lang in LANGUAGES:
                if (mk, pid, lang) not in done:
                    continue
                rec = {"model_key": mk, "model": MODELS[mk][0], "prompt_id": pid, "language": lang}
                for order in ("AB", "BA"):
                    sub = calls[(calls.model_key == mk) & (calls.language == lang) & (calls.order == order)]
                    a = sub[sub.prompt_id == "P0"].set_index("pair_id").selected
                    b = sub[sub.prompt_id == pid].set_index("pair_id").selected
                    j = pd.concat([a.rename("p0"), b.rename("v")], axis=1)
                    ok = j.p0.notna() & j.v.notna()
                    rec[f"flip_{order}"] = 100 * (j.p0[ok] != j.v[ok]).mean()
                    rec[f"n_used_{order}"] = int(ok.sum())
                    rec[f"n_excluded_{order}"] = int((~ok).sum())
                rec["flip_median"] = float(np.median([rec["flip_AB"], rec["flip_BA"]]))
                flip_rows.append(rec)
            sub = [r for r in flip_rows if r["model_key"] == mk and r["prompt_id"] == pid]
            if len(sub) == 3:
                rec = {"model_key": mk, "model": MODELS[mk][0], "prompt_id": pid, "language": "pooled"}
                for k in ["flip_AB", "flip_BA", "flip_median"]:
                    rec[k] = float(np.mean([r[k] for r in sub]))
                for k in ["n_used_AB", "n_excluded_AB", "n_used_BA", "n_excluded_BA"]:
                    rec[k] = int(sum(r[k] for r in sub))
                flip_rows.append(rec)
    flips = pd.DataFrame(flip_rows)

    # ------------------------------------------------ write
    (X / "summary").mkdir(exist_ok=True)
    (X / "tables").mkdir(exist_ok=True)
    (X / "pair_level").mkdir(exist_ok=True)
    cm.to_csv(X / "summary/cell_metrics.csv", index=False)
    con.to_csv(X / "summary/paired_contrasts.csv", index=False)
    flips.to_csv(X / "summary/flip_rates.csv", index=False)
    pl.to_csv(X / "pair_level/pair_level.csv", index=False)

    table = build_table(cm, con, flips)
    table.to_csv(X / "tables/prompt_variant_table.csv", index=False)
    md = to_markdown(table)
    (X / "tables/prompt_variant_table.md").write_text(md, encoding="utf-8")
    write_manifest(calls)

    if args.show:
        mk, pid, lang = args.show.split(":")
        sub = table[(table["Model"] == MODELS[mk][0]) & (table["Language"] == lang) & table["Prompt"].isin(["P0", pid])]
        print(to_markdown(sub))
        diag = cm[(cm.model_key == mk) & (cm.language == lang) & cm.prompt_id.isin(["P0", pid])]
        print(diag[["prompt_id", "n_calls", "parse_fail_calls", "parse_fail_pairs", "c_zero_pairs", "c_missing_pairs",
                    "multi_verdict_calls", "max_token_calls"]].to_string(index=False))
    else:
        print(md)


def fmt_ci(con, mk, pid, lang, metric):
    r = con[(con.model_key == mk) & (con.prompt_id == pid) & (con.language == lang) & (con.metric == metric)]
    if r.empty:
        return ""
    r = r.iloc[0]
    return f"{r.delta_pp:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}]"


def build_table(cm, con, flips) -> pd.DataFrame:
    order_lang = {l: k for k, l in enumerate(LANGUAGES + ["pooled"])}
    order_prompt = {p: k for k, p in enumerate(PROMPTS)}
    order_model = {m: k for k, m in enumerate(MODELS)}
    cm = cm.assign(_m=cm.model_key.map(order_model), _l=cm.language.map(order_lang), _p=cm.prompt_id.map(order_prompt))
    rows = []
    for r in cm.sort_values(["_m", "_l", "_p"]).itertuples():
        f = flips[(flips.model_key == r.model_key) & (flips.prompt_id == r.prompt_id) & (flips.language == r.language)] \
            if len(flips) else pd.DataFrame()
        f = f.iloc[0] if len(f) else None
        rows.append({
            "Model": r.model, "Language": r.language, "Prompt": r.prompt_id,
            "Valid accuracy (%)": f"{r.valid_accuracy:.1f}",
            "Effective accuracy (%)": f"{r.effective_accuracy:.1f} ({r.effective_accuracy - r.valid_accuracy:+.1f})",
            "Swap error (%)": f"{r.swap_error:.1f}",
            "S = conflict + parse fail (%)": f"{r.swap_conflict:.1f} + {r.swap_parse_fail:.1f}",
            "D (%)": f"{r.order_avg_accuracy:.1f}",
            "dS vs P0 (pp) [95% CI]": fmt_ci(con, r.model_key, r.prompt_id, r.language, "swap_error"),
            "dE vs P0 (pp) [95% CI]": fmt_ci(con, r.model_key, r.prompt_id, r.language, "effective_accuracy"),
            "dD vs P0 (pp) [95% CI]": fmt_ci(con, r.model_key, r.prompt_id, r.language, "order_avg_accuracy"),
            "Flip vs P0 AB / BA / median (%)": "" if f is None else
                f"{f.flip_AB:.1f} / {f.flip_BA:.1f} / {f.flip_median:.1f}",
            "Flip excluded AB / BA": "" if f is None else f"{int(f.n_excluded_AB)} / {int(f.n_excluded_BA)}",
        })
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    if table.empty:
        return "(no complete cells)\n"
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if k < 3 else "---:" for k in range(len(cols))) + "|"]
    for r in table.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    note = ("\nEffective accuracy parentheses: effective minus valid accuracy (pp), as in Table 3(b). "
            "dS/dE/dD: variant minus P0 on the same 1,000 pairs per language; paired snippet-cluster bootstrap "
            "(10,000 replicates, seed 42, product weights), pointwise 95% percentile intervals, no multiplicity "
            "adjustment. Pooled rows average the three languages with equal weight. Flip: same pair and order, "
            "selected snippet differs from P0; pairs with a parse failure in either condition are excluded.\n")
    return "\n".join(lines) + "\n" + note


def write_manifest(calls: pd.DataFrame) -> None:
    events = read_jsonl(X / "logs/events.jsonl") if (X / "logs/events.jsonl").exists() else pd.DataFrame()
    m = {"experiment": "prompt-variant sensitivity (P1 minimal, P2 paraphrased rubric with reversed criteria order, "
                       "P3 P0 + order-irrelevance sentence) vs archived P0",
         "output_root": str(X), "condition": CONDITION,
         "pairs_file": str(PAIRS_PATH), "pairs_file_sha256": sha256_file(PAIRS_PATH),
         "prompts": {}, "models": {}, "calls": {}, "replay_gate": {}}
    for pid in PROMPTS:
        p = X / "prompts" / f"{pid}.txt"
        raw = p.read_bytes()
        m["prompts"][pid] = {"path": str(p), "file_sha256": hashlib.sha256(raw).hexdigest(),
                             "template_sha256": hashlib.sha256(raw.decode().rstrip("\n").encode()).hexdigest()}
    gpus = {}
    gpu_csv = X / "env/gpus_at_start.csv"
    if gpu_csv.exists():
        g = pd.read_csv(gpu_csv, skipinitialspace=True)
        gpus = {int(r["index"]): {"name": r["name"], "uuid": r["uuid"]} for _, r in g.iterrows()}
    for key, (label, base_path) in MODELS.items():
        info = {"label": label, "baseline_p0_raw": str(base_path), "baseline_p0_raw_sha256": sha256_file(base_path)}
        for phase in ("replay", "main"):
            p = X / "config" / f"{key}_{phase}_execution_manifest.json"
            if p.exists():
                em = json.loads(p.read_text())
                physical = int(em["cuda_visible_devices"]) if str(em.get("cuda_visible_devices", "")).isdigit() else None
                info.update({"model_id": em["model_id"], "model_revision": em["model_revision"],
                             "python_executable": em["python_executable"], "transformers": em["transformers"],
                             "torch": em["torch"], "physical_gpu": physical,
                             "gpu": gpus.get(physical, {"name": em.get("gpu_name")}),
                             "logit_capture": em["logit_capture"]})
                info[f"{phase}_execution_manifest"] = str(p)
            if len(events):
                ev = events[(events.get("model") == key) & (events.get("phase") == phase)] if "model" in events else pd.DataFrame()
                if len(ev):
                    info[f"{phase}_started_at_utc"] = ev[ev.type == "phase_start"]["at"].min()
                    fin = ev[ev.type == "phase_done"]
                    info[f"{phase}_finished_at_utc"] = fin["at"].max() if len(fin) else None
                    info[f"{phase}_technical_errors"] = int((ev.type == "technical_error").sum())
        m["models"][key] = info
        sub = calls[(calls.model_key == key) & (calls.prompt_id != "P0")]
        per = {}
        for (pid, lang), g in sub.groupby(["prompt_id", "language"]):
            per[f"{pid}_{lang}"] = {"calls": int(len(g)), "parse_failures": int(g.parsed_choice.isna().sum())}
        m["calls"][key] = {"main_calls": int(len(sub)), "main_parse_failures": int(sub.parsed_choice.isna().sum()),
                           "per_cell": per}
    rc = X / "replay_gate/replay_comparison.csv"
    if rc.exists():
        m["replay_gate"] = {"result": pd.read_csv(rc).to_dict(orient="records"),
                            "passed_at_utc": (X / "replay_gate/GATE_PASSED").read_text().strip()
                            if (X / "replay_gate/GATE_PASSED").exists() else None,
                            "note": "replay calls are excluded from all experiment counts"}
    (X / "manifest.json").write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
