#!/usr/bin/env python3
"""E1 analysis: validation, pair-level tables, paired image-minus-text contrasts,
snippet-cluster bootstrap intervals, transitions, timing.

Image arms
  archive : the archived RQ1 image records (raw.jsonl + effective logits)
  rerun   : images re-run in the same environment as the text calls (if present)
Scopes
  pilot   : the 1,000 pilot pairs per language
  full    : all 3,000 pairs per language
A scope is analysed for a model only when every call of that scope exists.
All rates are percentages; all contrasts are percentage points (image - text).

dornfix copy (2026-12-19): human preference and rating-gap stratum are read from
$LABEL_DIR/rq1_pairs_9000_seed42.csv (instead of inputs/scoring_key.csv, which was
derived from the same file) and the snippet table from $LABEL_DIR; only the pairs in that
file are analysed. Raw calls and manifests are read from results/; outputs go to
results_dornfix_original/ (LABEL_DIR = labels_dorn_corrected/original) or results_dornfix/
(LABEL_DIR = labels_dorn_corrected).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
E1 = Path(__file__).resolve().parents[2]
PKG = E1.parent / "original_archive"
SPEC = E1 / "inputs"
RES = E1 / "results"                      # inputs: raw/ and manifests/ (read only)
LABEL_DIR = Path(os.environ["LABEL_DIR"]).resolve()
_LBL = E1.parent / "labels_dorn_corrected"
OUT = {_LBL / "original": E1 / "results_dornfix_original", _LBL: E1 / "results_dornfix"}[LABEL_DIR]
OUT.mkdir(exist_ok=True)
MODELS = ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]
LABEL = {"qwen": "Qwen2.5-VL-7B", "qwen3": "Qwen3-VL-8B", "gemma": "Gemma-3-12B",
         "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B"}
LANGS = ["java", "python", "cuda"]
EXPECTED_IMAGE = {"qwen": (45.78, 64.16), "qwen3": (28.40, 59.91), "gemma": (21.79, 62.01),
                  "gemma4": (14.91, 64.62), "internvl3_5": (33.10, 62.30)}
SEED, B = 20261216, 10000
IND = ["accepted", "accepted_correct", "parse_failure_pair", "discordant", "avg_correct",
       "avg_correct_discordant", "AA", "BB"]
METRICS = ["rejection", "parse_failure", "discordance", "conditional_accuracy", "yield",
           "average_accuracy", "random_completion", "average_minus_random_completion",
           "average_accuracy_on_discordant", "AA", "BB"]
CELLS = ["image_only_reject", "text_only_reject", "both_accept_winner_flip",
         "both_accept_same_winner", "both_reject"]
LOG: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


# ---------------------------------------------------------------- inputs
def load_design() -> pd.DataFrame:
    ab = pd.read_csv(SPEC / "jobs_AB.csv")
    ba = pd.read_csv(SPEC / "jobs_BA.csv")
    key = pd.read_csv(LABEL_DIR / "rq1_pairs_9000_seed42.csv",
                      usecols=["protocol_pair_id", "human_preference", "difficulty"])
    assert (ab.protocol_pair_id == ba.protocol_pair_id).all()
    assert (ab["first"] == ba["second"]).all() and (ab["second"] == ba["first"]).all()
    d = ab.rename(columns={"first": "snippet_i", "second": "snippet_j"})[
        ["protocol_pair_id", "language", "pilot", "snippet_i", "snippet_j"]]
    d = d.merge(key[["protocol_pair_id", "human_preference", "difficulty"]],
                on="protocol_pair_id", validate="one_to_one")
    assert len(d) == len(key) and d.human_preference.isin(set(d.snippet_i) | set(d.snippet_j)).all()
    assert ((d.human_preference == d.snippet_i) | (d.human_preference == d.snippet_j)).all()
    snip = pd.read_csv(LABEL_DIR / "snippets_552_with_human_ratings.csv",
                       usecols=["rq0_id", "language", "raw_code"])
    snip["ws_key"] = snip.language + "\x00" + snip.raw_code.map(lambda s: re.sub(r"\s+", " ", s).strip())
    snip["cluster"] = snip.groupby("ws_key").ngroup()
    cl = snip.set_index("rq0_id").cluster
    d["cluster_i"] = d.snippet_i.map(cl)
    d["cluster_j"] = d.snippet_j.map(cl)
    log(f"design: {len(d)} pairs; whitespace-normalised clusters per language: "
        f"{snip.groupby('language').cluster.nunique().to_dict()} (552 snippets)")
    return d


def load_calls(model: str, arm: str) -> pd.DataFrame | None:
    """Return one row per call: protocol_pair_id, order, parsed, margin, first, second."""
    if arm == "archive":
        base = PKG / f"results/rq1_viability/raw_inference/{model}"
        raw = pd.read_json(base / "raw.jsonl", lines=True).rename(columns={"pair_id": "protocol_pair_id"})
        if (base / "effective_logits.jsonl").exists():
            eff = pd.read_json(base / "effective_logits.jsonl", lines=True).rename(
                columns={"pair_id": "protocol_pair_id"})
            raw = raw.merge(eff[["protocol_pair_id", "order", "effective_margin"]],
                            on=["protocol_pair_id", "order"], validate="one_to_one")
        else:
            raw["effective_margin"] = raw["margin"]
        raw["latency_s"] = np.nan
    else:
        parts = []
        for order in ("AB", "BA"):
            path = RES / f"raw/{model}/{arm}_{order}.jsonl"
            if not path.exists():
                return None
            parts.append(pd.read_json(path, lines=True))
        raw = pd.concat(parts, ignore_index=True)
    out = raw[["protocol_pair_id", "order", "parsed_choice", "effective_margin",
               "snippet_first", "snippet_second", "raw_output", "gen_tokens"]].copy()
    for col in ("reached_max_new_tokens", "input_tokens", "latency_s", "attempts",
                "argmax_matches_parsed", "effective_argmax_matches_parsed", "token_family",
                "verdict_token_id", "token_id_A", "token_id_B", "created_at_utc", "session_id"):
        out[col] = raw[col] if col in raw else np.nan
    return out


def pair_level(calls: pd.DataFrame, design: pd.DataFrame, tag: str) -> pd.DataFrame:
    dup = int(calls.duplicated(["protocol_pair_id", "order"]).sum())
    if dup:
        raise RuntimeError(f"{tag}: {dup} duplicate calls")
    wide = {}
    for order in ("AB", "BA"):
        c = calls[calls.order == order].set_index("protocol_pair_id")
        wide[order] = c
    p = design.set_index("protocol_pair_id").copy()
    for order in ("AB", "BA"):
        c = wide[order].reindex(p.index)
        p[f"has_{order}"] = c.order.notna()
        exp_first = p.snippet_i if order == "AB" else p.snippet_j
        exp_second = p.snippet_j if order == "AB" else p.snippet_i
        ok = (~p[f"has_{order}"]) | ((c.snippet_first == exp_first) & (c.snippet_second == exp_second))
        if not ok.all():
            raise RuntimeError(f"{tag}: presented-order mapping error in {order}")
        parsed = c.parsed_choice.where(c.parsed_choice.isin(["A", "B"]))
        p[f"parsed_{order}"] = parsed
        p[f"choice_{order}"] = np.where(parsed == "A", exp_first, np.where(parsed == "B", exp_second, None))
        p[f"margin_{order}"] = c.effective_margin.astype(float)
    p["complete_calls"] = p.has_AB & p.has_BA
    both = p.parsed_AB.notna() & p.parsed_BA.notna()
    p["parse_failure_pair"] = p.complete_calls & ~both
    p["accepted"] = both & (p.choice_AB == p.choice_BA)
    p["discordant"] = both & (p.choice_AB != p.choice_BA)
    p["AA"] = both & (p.parsed_AB == "A") & (p.parsed_BA == "A")
    p["BB"] = both & (p.parsed_AB == "B") & (p.parsed_BA == "B")
    assert ((p.AA | p.BB) == p.discordant).all()
    p["strict_choice"] = np.where(p.accepted, p.choice_AB, None)
    p["accepted_correct"] = p.accepted & (p.strict_choice == p.human_preference)
    p["content_margin_c"] = (p.margin_AB - p.margin_BA) / 2
    p["position_margin_b"] = (p.margin_AB + p.margin_BA) / 2
    c = p.content_margin_c
    p["margin_missing"] = c.isna() & p.complete_calls
    p["content_tie"] = c.eq(0)
    p["avg_choice"] = np.where(c > 0, p.snippet_i, np.where(c < 0, p.snippet_j, None))
    p["avg_correct"] = (p.avg_choice == p.human_preference)
    p["avg_correct_discordant"] = p.avg_correct & p.discordant
    return p.reset_index()


# ---------------------------------------------------------------- metrics
def metrics_from_sums(S: np.ndarray, N: np.ndarray) -> dict[str, np.ndarray]:
    """S[..., k] are (weighted) sums of IND columns; N the (weighted) pair totals."""
    acc, accc, pf, disc, avg, avgd, aa, bb = [S[..., k] for k in range(len(IND))]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {
            "rejection": 1 - acc / N,
            "parse_failure": pf / N,
            "discordance": disc / N,
            "conditional_accuracy": np.where(acc > 0, accc / acc, np.nan),
            "yield": accc / N,
            "average_accuracy": avg / N,
            "average_accuracy_on_discordant": np.where(disc > 0, avgd / disc, np.nan),
            "AA": aa / N,
            "BB": bb / N,
        }
    out["random_completion"] = out["yield"] + out["rejection"] / 2
    out["average_minus_random_completion"] = out["average_accuracy"] - out["random_completion"]
    return {k: 100 * v for k, v in out.items()}


def transition_cells(img: pd.DataFrame, txt: pd.DataFrame) -> np.ndarray:
    ia, ta = img.accepted.to_numpy(), txt.accepted.to_numpy()
    same = (img.strict_choice.to_numpy() == txt.strict_choice.to_numpy())
    cells = np.stack([~ia & ta, ia & ~ta, ia & ta & ~same, ia & ta & same, ~ia & ~ta], axis=1)
    assert (cells.sum(axis=1) == 1).all()
    return cells.astype(np.float32)


def bootstrap_weights(design_lang: pd.DataFrame, rng: np.random.Generator):
    """Yield chunks of pair weights: product of the draw counts of the two end points."""
    clusters = np.unique(np.concatenate([design_lang.cluster_i, design_lang.cluster_j]))
    index = {c: k for k, c in enumerate(clusters)}
    gi = design_lang.cluster_i.map(index).to_numpy()
    gj = design_lang.cluster_j.map(index).to_numpy()
    G = len(clusters)
    for start in range(0, B, 500):
        n = min(500, B - start)
        counts = rng.multinomial(G, np.full(G, 1.0 / G), size=n).astype(np.float32)
        yield counts[:, gi] * counts[:, gj]


def percentile_ci(x: np.ndarray):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def boot_p(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    le, ge = (x <= 0).sum(), (x >= 0).sum()
    return float(min(1.0, 2 * (min(le, ge) + 1) / (len(x) + 1)))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[k]))
        out[k] = running
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    design = load_design()
    tables: dict[tuple[str, str], pd.DataFrame] = {}
    val_rows = []
    for m in MODELS:
        for arm in ("archive", "text", "image"):
            calls = load_calls(m, arm)
            if calls is None or calls.empty:
                continue
            p = pair_level(calls, design, f"{m}/{arm}")
            tables[(m, arm)] = p
            parsed_fail = int(calls.parsed_choice.isna().sum())
            val_rows.append({
                "model_key": m, "arm": arm, "calls": len(calls),
                "pairs_with_both_orders": int(p.complete_calls.sum()),
                "pilot_pairs_complete": int((p.complete_calls & p.pilot).sum()),
                "duplicate_calls": 0, "mapping_errors": 0,
                "parse_failure_calls": parsed_fail,
                "reached_max_new_tokens_calls": int(pd.Series(calls.reached_max_new_tokens).fillna(False).astype(bool).sum()),
                "margin_missing_calls": int(calls.effective_margin.isna().sum()),
                "margin_tie_calls": int((calls.effective_margin == 0).sum()),
                "non_exact_outputs": int((~calls.raw_output.astype(str).str.fullmatch(r"FINAL_VERDICT: [AB]")).sum()),
                "effective_argmax_mismatch_on_parsed": (
                    int((calls.parsed_choice.notna() & ~calls.effective_argmax_matches_parsed.fillna(False).astype(bool)).sum())
                    if arm != "archive" else np.nan),
                "token_families": json.dumps(calls.token_family.value_counts(dropna=True).to_dict()),
                "verdict_token_ids": json.dumps({str(int(k)): int(v) for k, v in calls.verdict_token_id.value_counts(dropna=True).items()}),
                "retried_calls": int((pd.Series(calls.attempts).fillna(1) > 1).sum()),
                "max_input_tokens": float(pd.Series(calls.input_tokens).max()),
                "content_tie_pairs": int(p.content_tie.sum()),
            })
    validation = pd.DataFrame(val_rows)
    validation.to_csv(OUT / "validation_calls.csv", index=False)
    log("\n== call-level validation\n" + validation.drop(columns=["token_families", "verdict_token_ids"]).to_string(index=False))

    # ---- step 1: reproduce the archived image numbers from the archive
    rep_rows = []
    for m in MODELS:
        p = tables[(m, "archive")]
        assert p.complete_calls.all()
        rej = 100 * (1 - p.accepted.mean())
        avg = 100 * p.avg_correct.mean()
        erej, eavg = EXPECTED_IMAGE[m]
        # cross-check against the packaged pair-level tables
        pl = pd.concat([pd.read_csv(f) for f in sorted((PKG / "results/rq1_viability/pair_level").glob("*.csv"))])
        pl = pl[pl.model_key == m].set_index("pair_id").reindex(p.protocol_pair_id)
        deb = pl.debiased_correct.astype(bool).to_numpy()
        rep_rows.append({
            "model_key": m, "rejection_pct": round(rej, 2), "expected_rejection_pct": erej,
            "average_accuracy_pct": round(avg, 2), "expected_average_accuracy_pct": eavg,
            "match": bool(round(rej, 2) == erej and round(avg, 2) == eavg),
            "pair_level_valid_agree": int((pl.valid.astype(bool).to_numpy() == p.accepted.to_numpy()).sum()),
            "pair_level_debiased_agree": int((deb == p.avg_correct.to_numpy()).sum()),
        })
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(OUT / "image_reproduction_check.csv", index=False)
    log(f"\n== reproduction of archived image numbers (archive, {len(design):,} pairs)\n" + rep.to_string(index=False))

    # ---- scopes
    def scope_mask(scope: str) -> np.ndarray:
        return design.pilot.to_numpy() if scope == "pilot" else np.ones(len(design), bool)

    def available(m: str, arm: str, scope: str) -> bool:
        if (m, arm) not in tables:
            return False
        return bool(tables[(m, arm)].complete_calls.to_numpy()[scope_mask(scope)].all())

    metric_rows, delta_rows, trans_rows, paired_frames = [], [], [], []
    for scope in ("pilot", "full"):
        mask = scope_mask(scope)
        arms_ok = {(m, a) for m in MODELS for a in ("archive", "text", "image") if available(m, a, scope)}
        text_models = [m for m in MODELS if (m, "text") in arms_ok]
        log(f"\n== scope={scope}: text complete for {text_models}; "
            f"image re-run complete for {[m for m in MODELS if (m, 'image') in arms_ok]}")
        if not text_models:
            continue
        rng = np.random.default_rng(SEED)  # same draws for every model and input type
        point, boot = {}, {}
        tpoint, tboot = {}, {}
        for lang in LANGS:
            lmask = mask & (design.language == lang).to_numpy()
            dl = design[lmask]
            X = {k: tables[k].loc[lmask, IND].to_numpy(np.float32) for k in arms_ok}
            T = {}
            for m in text_models:
                for img in ("archive", "image"):
                    if (m, img) in arms_ok:
                        T[(m, img)] = transition_cells(tables[(m, img)][lmask], tables[(m, "text")][lmask])
            for k, x in X.items():
                point[(k, lang)] = metrics_from_sums(x.sum(0), np.float64(len(dl)))
            for k, t in T.items():
                tpoint[(k, lang)] = 100 * t.mean(0)
            sums = {k: [] for k in X}
            tsums = {k: [] for k in T}
            totals = []
            for W in bootstrap_weights(dl, rng):
                totals.append(W.sum(1))
                for k, x in X.items():
                    sums[k].append(W @ x)
                for k, t in T.items():
                    tsums[k].append(W @ t)
            N = np.concatenate(totals).astype(np.float64)
            for k in X:
                boot[(k, lang)] = metrics_from_sums(np.concatenate(sums[k]).astype(np.float64), N)
            for k in T:
                tboot[(k, lang)] = 100 * np.concatenate(tsums[k]).astype(np.float64) / N[:, None]

        def lang_mean(store, k, metric):
            return np.mean([store[(k, lang)][metric] for lang in LANGS], axis=0)

        for k in sorted(arms_ok):
            m, arm = k
            for lang in LANGS + ["equal_weight_mean"]:
                row = {"scope": scope, "model_key": m, "input": arm, "language": lang,
                       "n_pairs": int((mask & (design.language == lang).to_numpy()).sum()) if lang in LANGS else int(mask.sum())}
                for metric in METRICS:
                    if lang in LANGS:
                        est, bs = point[(k, lang)][metric], boot[(k, lang)][metric]
                    else:
                        est, bs = lang_mean(point, k, metric), lang_mean(boot, k, metric)
                    lo, hi = percentile_ci(bs)
                    row[f"{metric}_pct"] = float(est)
                    row[f"{metric}_ci_lo"] = lo
                    row[f"{metric}_ci_hi"] = hi
                metric_rows.append(row)

        for img in ("archive", "image"):
            pvals = {}
            for m in text_models:
                if (m, img) not in arms_ok:
                    continue
                for lang in LANGS + ["equal_weight_mean"]:
                    for metric in METRICS:
                        if lang in LANGS:
                            est = point[((m, img), lang)][metric] - point[((m, "text"), lang)][metric]
                            bs = boot[((m, img), lang)][metric] - boot[((m, "text"), lang)][metric]
                        else:
                            est = lang_mean(point, (m, img), metric) - lang_mean(point, (m, "text"), metric)
                            bs = lang_mean(boot, (m, img), metric) - lang_mean(boot, (m, "text"), metric)
                        lo, hi = percentile_ci(bs)
                        p = boot_p(bs)
                        primary = bool(metric == "rejection" and lang == "equal_weight_mean")
                        if primary:
                            pvals[m] = p
                        delta_rows.append({
                            "scope": scope, "image_arm": img, "model_key": m, "language": lang,
                            "metric": metric, "image_minus_text_pp": float(est),
                            "ci95_lo": lo, "ci95_hi": hi, "bootstrap_p_two_sided": p,
                            "primary_comparison": primary, "holm_p": np.nan,
                            "bootstrap_replicates_used": int((~np.isnan(bs)).sum()),
                        })
                    cells_est = (tpoint[((m, img), lang)] if lang in LANGS
                                 else np.mean([tpoint[((m, img), l)] for l in LANGS], axis=0))
                    cells_bs = (tboot[((m, img), lang)] if lang in LANGS
                                else np.mean([tboot[((m, img), l)] for l in LANGS], axis=0))
                    row = {"scope": scope, "image_arm": img, "model_key": m, "language": lang}
                    for c, name in enumerate(CELLS):
                        lo, hi = percentile_ci(cells_bs[:, c])
                        row[f"{name}_pct"] = float(cells_est[c])
                        row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = lo, hi
                    row["cells_sum_pct"] = float(np.sum(cells_est))
                    net = cells_est[0] - cells_est[1]
                    row["net_image_only_minus_text_only_pp"] = float(net)
                    trans_rows.append(row)
            adj = holm(pvals)
            for r in delta_rows:
                if r["scope"] == scope and r["image_arm"] == img and r["primary_comparison"]:
                    r["holm_p"] = adj[r["model_key"]]
                    r["holm_family_size"] = len(pvals)

        # paired pair-level table for this scope
        for m in text_models:
            t = tables[(m, "text")][mask]
            cols = ["parsed_AB", "parsed_BA", "choice_AB", "choice_BA", "margin_AB", "margin_BA",
                    "accepted", "discordant", "parse_failure_pair", "AA", "BB", "strict_choice",
                    "accepted_correct", "content_margin_c", "position_margin_b", "content_tie",
                    "avg_choice", "avg_correct"]
            f = t[["protocol_pair_id", "language", "pilot", "difficulty", "snippet_i", "snippet_j",
                   "cluster_i", "cluster_j", "human_preference"]].copy()
            f.insert(0, "model_key", m)
            f.insert(0, "scope", scope)
            for arm, prefix in (("text", "text"), ("archive", "image_archive"), ("image", "image_rerun")):
                if (m, arm) in arms_ok:
                    a = tables[(m, arm)][mask]
                    assert (a.protocol_pair_id.to_numpy() == f.protocol_pair_id.to_numpy()).all()
                    for c in cols:
                        f[f"{prefix}_{c}"] = a[c].to_numpy()
            for img, prefix in (("archive", "image_archive"), ("image", "image_rerun")):
                if (m, img) in arms_ok:
                    cells = transition_cells(tables[(m, img)][mask], t)
                    f[f"transition_vs_{prefix}"] = np.array(CELLS)[cells.argmax(1)]
            paired_frames.append(f)

    if metric_rows:
        pd.DataFrame(metric_rows).to_csv(OUT / "metrics_by_model_language.csv", index=False)
        deltas = pd.DataFrame(delta_rows)
        deltas.to_csv(OUT / "paired_deltas_ci.csv", index=False)
        pd.DataFrame(trans_rows).to_csv(OUT / "transitions.csv", index=False)
        paired = pd.concat(paired_frames, ignore_index=True)
        # the widest scope per model is the definitive paired table
        best = paired.groupby("model_key").scope.transform(lambda s: "full" if (s == "full").any() else "pilot")
        paired[paired.scope == best].to_csv(OUT / "paired.csv", index=False)
        prim = deltas[deltas.primary_comparison]
        log("\n== primary contrast: rejection, image - text (pp), equal-weight language mean\n"
            + prim[["scope", "image_arm", "model_key", "image_minus_text_pp", "ci95_lo", "ci95_hi",
                    "bootstrap_p_two_sided", "holm_p"]].round(4).to_string(index=False))
        tr = pd.DataFrame(trans_rows)
        log("\n== transitions (%), equal-weight language mean\n"
            + tr[tr.language == "equal_weight_mean"][["scope", "image_arm", "model_key"] + [c + "_pct" for c in CELLS] + ["cells_sum_pct"]].round(2).to_string(index=False))

    # ---- timing
    trows = []
    for m in MODELS:
        for arm in ("text", "image"):
            for order in ("AB", "BA"):
                man = RES / f"manifests/{m}_{arm}_{order}.json"
                raw = RES / f"raw/{m}/{arm}_{order}.jsonl"
                if not (man.exists() and raw.exists()):
                    continue
                mf = json.loads(man.read_text())
                d = pd.read_json(raw, lines=True)
                sessions = mf["sessions"]
                trows.append({
                    "model_key": m, "input": arm, "order": order, "calls": len(d),
                    "sessions": len(sessions),
                    "gpu_seconds_generation": round(float(d.latency_s.sum()), 1),
                    "session_wall_seconds_incl_load": round(sum(s.get("elapsed_s", 0) for s in sessions), 1),
                    "mean_latency_s": round(float(d.latency_s.mean()), 4),
                    "p95_latency_s": round(float(d.latency_s.quantile(0.95)), 4),
                    "calls_per_second": round(len(d) / max(float(d.latency_s.sum()), 1e-9), 3),
                    "peak_memory_mib": max((s.get("peak_memory_mib") or 0) for s in sessions),
                    "mean_input_tokens": round(float(d.input_tokens.mean()), 1) if "input_tokens" in d else np.nan,
                    "max_input_tokens": int(d.input_tokens.max()) if "input_tokens" in d else np.nan,
                    "gpu": sessions[-1]["environment"]["cuda_device_name"],
                    "gpu_memory_mib": sessions[-1]["environment"]["cuda_total_memory_mib"],
                    "transformers": sessions[-1]["environment"]["transformers"],
                    "torch": sessions[-1]["environment"]["torch"],
                    "slurm_jobs": ",".join(str(s["environment"].get("slurm_job_id")) for s in sessions),
                    "first_call_utc": str(d.created_at_utc.min()), "last_call_utc": str(d.created_at_utc.max()),
                })
    if trows:
        timing = pd.DataFrame(trows)
        timing.to_csv(OUT / "timing.csv", index=False)
        log("\n== timing\n" + timing[["model_key", "input", "order", "calls", "gpu_seconds_generation",
                                     "calls_per_second", "peak_memory_mib", "max_input_tokens"]].to_string(index=False))
        log(f"total generation GPU-hours: {timing.gpu_seconds_generation.sum() / 3600:.2f}; "
            f"session wall GPU-hours incl. model load: {timing.session_wall_seconds_incl_load.sum() / 3600:.2f}")
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "logs/analysis_validation.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
