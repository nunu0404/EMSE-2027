#!/usr/bin/env python3
"""E3 analysis: verdict quality, cost and transcript quality per route.

Reads raw/pair_calls.jsonl, raw/transcripts.jsonl, raw/manifest.json (never written),
the scoring key (opened only here) and writes CSV / LaTeX files to --out.
Nothing is imputed: unjudgeable pairs and invalid outputs stay in the denominator.

dornfix copy (2026-12-19): the scoring key is read from $LABEL_DIR/E3_scoring_ONLY.csv (no default); the pair set
is the set of pairs in that file (pairs absent from it, e.g. Java pairs dropped by the Dorn-Java re-alignment, are
removed from every analysis); --out has no default so that existing output folders are never written.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[3]   # dornfix: script lives in code/post/dornfix/
E3 = RUN.parents[1]
sys.path.insert(0, str(E3.parent / "common"))
import stats  # noqa: E402

ROUTES = ["image", "source", "rapid", "easy", "easy_pre", "self"]
OCR_ROUTES = ["rapid", "easy", "easy_pre", "self"]
LANGS = ["java", "python", "cuda"]
CER_BINS = [0, 0.02, 0.05, 0.10, 0.20, 0.40, np.inf]
csv.field_size_limit(10**9)


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def classify(r, pref):
    """-> dict with outcome, chosen, accepted, K, logit margin for X, logit-correct."""
    X, Y = r["X"], r["Y"]
    out = {"outcome": None, "chosen": "", "accepted": 0, "K": 0, "margin_x": np.nan, "logit_correct": 0,
           "logit_status": "missing"}
    if not r["judgeable"] or r.get("AB") is None or r.get("BA") is None:
        out["outcome"] = "unjudgeable"
        return out
    a, b = r["AB"].get("strict_choice"), r["BA"].get("strict_choice")
    if a is None or b is None:
        out["outcome"] = "invalid_output"
    else:
        ca = X if a == "A" else Y          # AB: A = X
        cb = Y if b == "A" else X          # BA: A = Y
        if ca == cb:
            out.update(outcome="accepted", chosen=ca, accepted=1, K=int(ca == pref))
        else:
            out["outcome"] = "order_discordant"
    ma, mb = r["AB"].get("effective_margin"), r["BA"].get("effective_margin")
    if ma is not None and mb is not None:
        m = (ma - mb) / 2.0                # mean over orders of logit(X) - logit(Y)
        out["margin_x"] = m
        if m == 0:
            out["logit_status"] = "tie"
        else:
            out["logit_status"] = "ok"
            out["logit_correct"] = int((X if m > 0 else Y) == pref)
    return out


def lev(a, b):
    from rapidfuzz.distance import Levenshtein
    return Levenshtein.distance(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RUN / "raw"))
    ap.add_argument("--out", required=True)   # dornfix: no default
    ap.add_argument("--reps", type=int, default=stats.B)
    ap.add_argument("--no-tokenizer", action="store_true", help="skip the token error rate")
    ap.add_argument("--extra-routes", default="", help="post hoc routes (self_strip, tess) reported outside the Holm family")
    args = ap.parse_args()
    global ROUTES, OCR_ROUTES
    EXTRA = [r for r in args.extra_routes.split(",") if r]
    ROUTES = ROUTES + EXTRA
    OCR_ROUTES = OCR_ROUTES + [r for r in EXTRA if r == "tess"]
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log.append(s)

    # ------------------------------------------------------------ inputs
    jobs = list(csv.DictReader(open(E3 / "jobs.csv")))
    pairs = [{"pair": j["pair"], "language": j["language"], "X": j["first"], "Y": j["second"]}
             for j in jobs if j["route"] == "image" and j["order"] == "AB"]
    assert len(pairs) == 900 and len({p["pair"] for p in pairs}) == 900
    pinfo = {p["pair"]: p for p in pairs}
    score = {r["protocol_pair_id"]: r for r in csv.DictReader(open(Path(os.environ["LABEL_DIR"]) / "E3_scoring_ONLY.csv"))}
    assert set(score) <= set(pinfo)   # dornfix: the label file defines the pair set (was: == all 900 job pairs)
    for p in pairs:
        if p["pair"] in score:
            assert score[p["pair"]]["human_preference"] in (p["X"], p["Y"]), p
    clusters = stats.snippet_clusters()

    rows = read_jsonl(raw / "pair_calls.jsonl")
    key = Counter((r["repeat"], r["route"], r["pair"]) for r in rows)
    dup = sum(v - 1 for v in key.values())
    reps_present = sorted({r["repeat"] for r in rows})
    say(f"pair rows {len(rows)}; duplicate keys {dup}; repeats {reps_present}")
    assert dup == 0
    limited = sorted({r["pair"] for r in rows if r["pair"] in score})   # dornfix: only pairs in the label file
    if len(limited) < len(score):   # dornfix: was 900
        say(f"NOTE: only {len(limited)} pairs present (pilot or partial run); denominators use these pairs")
    use_pairs = [p for p in pairs if p["pair"] in set(limited)]
    complete = {(rep, ro): sum(1 for p in use_pairs if (rep, ro, p["pair"]) in key)
                for rep in reps_present for ro in ROUTES}
    for (rep, ro), n in sorted(complete.items()):
        if n != len(use_pairs):
            say(f"INCOMPLETE repeat {rep} route {ro}: {n}/{len(use_pairs)} pairs")
    errs = read_jsonl(raw / "errors.jsonl") if (raw / "errors.jsonl").exists() else []
    say(f"infrastructure error records: {len(errs)}")

    # label mapping / input identity checks
    bad = 0
    for r in rows:
        p = pinfo[r["pair"]]
        bad += (r["X"], r["Y"], r["language"]) != (p["X"], p["Y"], p["language"])
        for o in ("AB", "BA"):
            c = r.get(o)
            if c:
                bad += (c["token_id_A"], c["token_id_B"]) not in ({(362, 425)} if c.get("strict_choice") else {(362, 425), (None, None)})   # post copy: Qwen3-VL-8B verdict token ids; none without a strict verdict
                if c.get("strict_choice"):
                    bad += c["verdict_token_id"] != {"A": 362, "B": 425}[c["strict_choice"]]
    say(f"mapping / token-id mismatches: {bad}")
    assert bad == 0
    # the judge input of the source route must be identical in every repeat
    h = defaultdict(set)
    for r in rows:
        if r["route"] in ("source", "image") and r.get("AB"):
            h[(r["route"], r["pair"])].add((r["AB"]["input_ids_sha256"], r["BA"]["input_ids_sha256"],
                                            r["AB"]["raw_output"], r["BA"]["raw_output"]))
    say(f"image/source pairs whose input or output differs between repeats: "
        f"{sum(len(v) > 1 for v in h.values())}")

    # dornfix: integrity checks above ran on all rows; pairs absent from the label file leave every analysis here
    n_all, dropped = len(rows), {r["pair"] for r in rows} - set(score)
    rows = [r for r in rows if r["pair"] in score]
    if dropped:
        say(f"dornfix: {len(dropped)} pairs ({n_all - len(rows)} pair rows) absent from the label file dropped; "
            f"{len(limited)} pairs scored; labels {os.environ['LABEL_DIR']}/E3_scoring_ONLY.csv")

    # ------------------------------------------------------------ pair level
    recs = []
    for r in rows:
        c = classify(r, score[r["pair"]]["human_preference"])
        rec = {"repeat": r["repeat"], "route": r["route"], "pair": r["pair"], "language": r["language"],
               "X": r["X"], "Y": r["Y"], "difficulty": score[r["pair"]]["difficulty"],
               "human_preference": score[r["pair"]]["human_preference"], **c,
               "raw_AB": (r.get("AB") or {}).get("raw_output"), "raw_BA": (r.get("BA") or {}).get("raw_output"),
               "cache_miss": r["cache_miss"], "cache_hit": r["cache_hit"],
               "transcript_status": json.dumps(r["transcript_status"]) if r["transcript_status"] else "",
               "resumed_route": r.get("resumed_route", False)}
        for k in ("t_decode", "t_preprocess", "t_transcribe", "t_assemble", "t_cache_lookup", "t_prompt_build",
                  "t_judge_AB", "t_judge_BA", "t_total", "cpu_s"):
            rec[k] = r.get(k)
        recs.append(rec)
    pl = pd.DataFrame(recs)
    pl.to_csv(out / "pair_level.csv", index=False)
    excl = pl[pl.outcome != "accepted"][["repeat", "route", "pair", "language", "outcome", "transcript_status",
                                         "raw_AB", "raw_BA"]]
    excl.to_csv(out / "exclusions.csv", index=False)

    # ------------------------------------------------------------ per repeat counts
    per = []
    for (rep, ro, lang), g in pl.groupby(["repeat", "route", "language"]):
        N, V, K = len(g), int(g.accepted.sum()), int(g.K.sum())
        per.append({"repeat": rep, "route": ro, "language": lang, "N": N, "V": V, "K": K,
                    "unjudgeable": int((g.outcome == "unjudgeable").sum()),
                    "invalid_output": int((g.outcome == "invalid_output").sum()),
                    "order_discordant": int((g.outcome == "order_discordant").sum()),
                    "V_over_N": V / N, "K_over_V": K / V if V else np.nan, "K_over_N": K / N,
                    "random_completion": K / N + (1 - V / N) / 2,
                    "logit_correct_over_N": g.logit_correct.mean(),
                    "logit_ties": int((g.logit_status == "tie").sum()),
                    "logit_missing": int((g.logit_status == "missing").sum())})
    per = pd.DataFrame(per)
    per.to_csv(out / "per_repeat.csv", index=False)
    # between-repeat stability of the pair outcome
    stab = pl.groupby(["route", "pair"]).agg(n=("outcome", "size"), kinds=("outcome", "nunique"),
                                             chosen=("chosen", "nunique")).reset_index()
    for ro in ROUTES:
        s = stab[stab.route == ro]
        say(f"route {ro}: pairs with outcome differing between repeats "
            f"{int(((s.kinds > 1) | (s.chosen > 1)).sum())}/{len(s)}")

    # ------------------------------------------------------------ pooled over repeats (pair means) + bootstrap
    pm = pl.groupby(["route", "pair"]).agg(acc=("accepted", "mean"), K=("K", "mean"),
                                           lc=("logit_correct", "mean")).reset_index()
    wide = {m: pm.pivot(index="pair", columns="route", values=m) for m in ("acc", "K", "lc")}
    rng = np.random.default_rng(stats.SEED)
    W, idx = {}, {}
    for lang in LANGS:
        ps = [p for p in use_pairs if p["language"] == lang]
        idx[lang] = [p["pair"] for p in ps]
        ci_ = np.array([clusters[p["X"]] for p in ps]); cj_ = np.array([clusters[p["Y"]] for p in ps])
        W[lang] = stats.pair_weights(ci_, cj_, rng, args.reps) if ps else None

    def boot(metric, ro):
        """per-language point + replicates of the weighted mean of a pair-level metric."""
        pt, bs = {}, {}
        for lang in LANGS:
            if not idx[lang] or ro not in wide[metric]:
                continue
            v = wide[metric][ro].reindex(idx[lang]).to_numpy(dtype=float)
            pt[lang] = np.nanmean(v) if (~np.isnan(v)).any() else np.nan
            bs[lang] = stats.wmean(v, W[lang])
        if pt:
            pt["mean"] = float(np.mean([pt[l] for l in pt]))
            bs["mean"] = np.mean([bs[l] for l in bs], axis=0)
        return pt, bs

    def ratio(ro):
        pt, bs = {}, {}
        for lang in LANGS:
            if not idx[lang] or ro not in wide["K"]:
                continue
            k = wide["K"][ro].reindex(idx[lang]).to_numpy(dtype=float)
            a = wide["acc"][ro].reindex(idx[lang]).to_numpy(dtype=float)
            ok = ~np.isnan(k)
            pt[lang] = k[ok].sum() / a[ok].sum() if a[ok].sum() else np.nan
            with np.errstate(invalid="ignore", divide="ignore"):
                bs[lang] = (W[lang][:, ok] @ k[ok]) / (W[lang][:, ok] @ a[ok])
        if pt:
            pt["mean"] = float(np.mean([pt[l] for l in pt]))
            bs["mean"] = np.mean([bs[l] for l in bs], axis=0)
        return pt, bs

    summ, store = [], {}
    for ro in ROUTES:
        kp, kb = boot("K", ro); ap_, ab = boot("acc", ro); lp, lb = boot("lc", ro); rp, rb = ratio(ro)
        store[ro] = (kp, kb)
        for lang in kp:
            rc_pt = kp[lang] + (1 - ap_[lang]) / 2
            rc_bs = kb[lang] + (1 - ab[lang]) / 2
            row = {"route": ro, "language": lang,
                   "N_pairs": len(idx[lang]) if lang != "mean" else sum(len(v) for v in idx.values())}
            for name, p_, b_ in (("K_over_N", kp[lang], kb[lang]), ("V_over_N", ap_[lang], ab[lang]),
                                 ("K_over_V", rp[lang], rb[lang]), ("random_completion", rc_pt, rc_bs),
                                 ("logit_accuracy", lp[lang], lb[lang])):
                lo, hi = stats.ci(b_)
                row.update({name: 100 * p_, name + "_lo": 100 * lo, name + "_hi": 100 * hi})
            summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)

    con, pv = [], {}
    for ro in ROUTES:
        if ro == "image" or "image" not in store or not store[ro][0]:
            continue
        for lang in store[ro][0]:
            d = store[ro][0][lang] - store["image"][0][lang]
            b = store[ro][1][lang] - store["image"][1][lang]
            lo, hi = stats.ci(b)
            p = stats.boot_p(b)
            con.append({"route": ro, "language": lang, "contrast": "route_minus_image_K_over_N_pp",
                        "estimate": 100 * d, "lo": 100 * lo, "hi": 100 * hi, "p_boot": p})
            if lang == "mean" and ro not in EXTRA:
                pv[ro] = p
    hp = stats.holm(pv) if pv else {}
    for c in con:
        c["p_holm_family5"] = hp.get(c["route"]) if c["language"] == "mean" else np.nan
    con = pd.DataFrame(con)
    con.to_csv(out / "contrasts.csv", index=False)

    # ------------------------------------------------------------ timing
    tim = []
    for (rep, ro), g in pl.groupby(["repeat", "route"]):
        t = g.t_total.to_numpy(dtype=float)
        tim.append({"repeat": rep, "route": ro, "pairs": len(g), "resumed": bool(g.resumed_route.any()),
                    "total_median_s": np.median(t), "total_p95_s": np.percentile(t, 95), "total_mean_s": t.mean(),
                    "sum_s": t.sum(), "s_per_1000_pairs_with_cache": 1000 * t.sum() / len(g),
                    "transcribe_sum_s": g.t_transcribe.sum(), "preprocess_sum_s": g.t_preprocess.sum(),
                    "decode_sum_s": g.t_decode.sum(), "assemble_sum_s": g.t_assemble.sum(),
                    "judge_sum_s": g.t_judge_AB.sum() + g.t_judge_BA.sum(),
                    "judge_pair_median_s": np.median(g.t_judge_AB + g.t_judge_BA),
                    "cpu_sum_s": g.cpu_s.sum(), "cache_miss": int(g.cache_miss.sum()),
                    "cache_hit": int(g.cache_hit.sum())})
    tim = pd.DataFrame(tim)

    tr = pd.DataFrame(read_jsonl(raw / "transcripts.jsonl")) if (raw / "transcripts.jsonl").exists() else pd.DataFrame()
    if len(tr):
        d = tr.duplicated(["repeat", "route", "snippet"]).sum()
        say(f"transcript rows {len(tr)}; duplicate (repeat, route, snippet) {int(d)}")
        tr["t_image_s"] = tr[["t_decode", "t_preprocess", "t_transcribe", "t_assemble"]].fillna(0).sum(axis=1)
        per_img = tr.groupby(["repeat", "route"]).t_image_s.agg(["mean", "median", lambda x: np.percentile(x, 95),
                                                                 "size"]).reset_index()
        per_img.columns = ["repeat", "route", "image_mean_s", "image_median_s", "image_p95_s", "images_transcribed"]
        tim = tim.merge(per_img, on=["repeat", "route"], how="left")
        # no-cache estimate: every pair pays two transcriptions at the mean per-image cost of this repeat
        tim["s_per_1000_pairs_no_cache_estimate"] = np.where(
            tim.route.isin(OCR_ROUTES),
            1000 * (2 * tim.image_mean_s + (tim.sum_s - tim.transcribe_sum_s - tim.preprocess_sum_s
                                            - tim.decode_sum_s - tim.assemble_sum_s) / tim.pairs),
            tim.s_per_1000_pairs_with_cache)
    man = json.loads((raw / "manifest.json").read_text())
    ev = [dict(e, session=s["session_id"]) for s in man["sessions"] for e in s.get("route_events", [])]
    evd = pd.DataFrame(ev)
    evd.to_csv(out / "route_events.csv", index=False)
    if len(evd) and "repeat" in evd:
        r_ = evd[evd.event == "route"][["repeat", "route", "position_in_repeat", "wall_s", "cpu_s",
                                        "peak_vram_allocated_mib", "peak_vram_reserved_mib",
                                        "peak_rss_mib_process_so_far", "mean_gpu_power_w"]]
        r_ = r_.rename(columns={"wall_s": "route_wall_s", "cpu_s": "route_cpu_s"})
        r_ = r_.groupby(["repeat", "route"], as_index=False).last()
        tim = tim.merge(r_, on=["repeat", "route"], how="left")
        tim["gpu_energy_wh_estimate"] = tim.mean_gpu_power_w * tim.route_wall_s / 3600
    tim.to_csv(out / "timing.csv", index=False)
    setup = [{"session": s["session_id"], "status": s.get("status"), "model_load_s": s.get("model_load_s"),
              "warmup_s": s.get("warmup_s"), "total_wall_s": s.get("total_wall_s"),
              "engine_init_s": json.dumps(s.get("engine_init_s")),
              "gpu": s["environment"].get("cuda_device_name"),
              "gpu_mem_mib": s["environment"].get("cuda_total_memory_mib"),
              "cpu_allowed": s.get("cpu_count_allowed"), "self_max_new_tokens": s.get("self_max_new_tokens")}
             for s in man["sessions"]]
    pd.DataFrame(setup).to_csv(out / "setup_times.csv", index=False)
    # across repeats
    agg = tim.groupby("route").agg(repeats=("repeat", "nunique"),
                                   median_s_mean=("total_median_s", "mean"), median_s_min=("total_median_s", "min"),
                                   median_s_max=("total_median_s", "max"), p95_s_mean=("total_p95_s", "mean"),
                                   s_per_1000_mean=("s_per_1000_pairs_with_cache", "mean"),
                                   s_per_1000_min=("s_per_1000_pairs_with_cache", "min"),
                                   s_per_1000_max=("s_per_1000_pairs_with_cache", "max"),
                                   cpu_s_per_1000=("cpu_sum_s", lambda x: 1000 * x.mean() / max(1, len(use_pairs)))
                                   ).reset_index()
    if "s_per_1000_pairs_no_cache_estimate" in tim:
        agg = agg.merge(tim.groupby("route").s_per_1000_pairs_no_cache_estimate.mean().rename(
            "s_per_1000_no_cache_estimate_mean").reset_index(), on="route")
    agg.to_csv(out / "timing_by_route.csv", index=False)

    # ------------------------------------------------------------ transcript quality
    tq_sum = pd.DataFrame()
    if len(tr):
        sys.path.insert(0, str(E3.parent / "common"))
        import prep_lib
        codes = prep_lib.load_codes()
        tok = None
        if not args.no_tokenizer:
            import core
            e1 = core.load_e1()
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(e1.snapshot_path(e1.MODELS["qwen"]["id"], e1.MODELS["qwen"]["revision"]))
        nows = lambda s: "".join(s.split())
        src_tok = {}
        q = []
        for r in tr.itertuples():
            src = codes[r.snippet]
            hyp = r.text or ""
            row = {"repeat": r.repeat, "route": r.route, "snippet": r.snippet, "status": r.status,
                   "source_chars": len(src), "transcript_chars": len(hyp),
                   "cer": lev(hyp, src) / len(src),
                   "cer_no_whitespace": lev(nows(hyp), nows(src)) / max(1, len(nows(src))),
                   "exact": int(hyp == src), "exact_no_whitespace": int(nows(hyp) == nows(src))}
            if tok is not None:
                if r.snippet not in src_tok:
                    src_tok[r.snippet] = tok.encode(src, add_special_tokens=False)
                ht = tok.encode(hyp, add_special_tokens=False)
                row["source_tokens"] = len(src_tok[r.snippet])
                row["token_error_rate"] = lev(ht, src_tok[r.snippet]) / len(src_tok[r.snippet])
            for k in ("truncated", "ended_with_eos", "gen_tokens", "n_boxes", "mean_confidence"):
                row[k] = getattr(r, k, None)
            q.append(row)
        tq = pd.DataFrame(q)
        tq.to_csv(out / "transcript_quality.csv", index=False)
        lang_of = {}
        for p in pairs:
            lang_of[p["X"]] = p["language"]; lang_of[p["Y"]] = p["language"]
        tq["language"] = tq.snippet.map(lang_of)
        g_ = []
        for keys, g in list(tq.groupby(["repeat", "route", "language"])) + \
                [((rep, ro, "all"), g) for (rep, ro), g in tq.groupby(["repeat", "route"])]:
            row = {"repeat": keys[0], "route": keys[1], "language": keys[2], "images": len(g),
                   "ok": int((g.status == "ok").sum()), "empty": int((g.status == "empty").sum()),
                   "truncated": int((g.status == "truncated").sum()),
                   "failed": int((~g.status.isin(["ok", "empty", "truncated"])).sum()),
                   "cer_mean": g.cer.mean(), "cer_median": g.cer.median(),
                   "cer_no_ws_mean": g.cer_no_whitespace.mean(), "cer_no_ws_median": g.cer_no_whitespace.median(),
                   "exact_no_ws": int(g.exact_no_whitespace.sum())}
            if "token_error_rate" in g:
                row.update(ter_mean=g.token_error_rate.mean(), ter_median=g.token_error_rate.median())
            g_.append(row)
        tq_sum = pd.DataFrame(g_)
        tq_sum.to_csv(out / "transcript_summary.csv", index=False)
        # identical transcripts across repeats?
        nun = tr.groupby(["route", "snippet"]).text.nunique()
        for ro in OCR_ROUTES:
            if ro in nun.index.get_level_values(0):
                say(f"route {ro}: images whose transcript differs between repeats {int((nun[ro] > 1).sum())}/{len(nun[ro])}")

        # transcript error vs verdict change relative to the source route (same repeat)
        cer = {(r.repeat, r.route, r.snippet): r.cer for r in tq.itertuples()}
        src = pl[pl.route == "source"].set_index(["repeat", "pair"])
        cv = []
        for r in pl[pl.route.isin(OCR_ROUTES)].itertuples():
            if (r.repeat, r.pair) not in src.index:
                continue
            s = src.loc[(r.repeat, r.pair)]
            m = max(cer.get((r.repeat, r.route, r.X), np.nan), cer.get((r.repeat, r.route, r.Y), np.nan))
            if r.outcome == "unjudgeable":
                rel = "unjudgeable"
            elif r.outcome == "accepted" and s.outcome == "accepted":
                rel = "same_choice" if r.chosen == s.chosen else "winner_flipped"
            elif r.outcome == s.outcome:
                rel = "same_non_acceptance"
            else:
                rel = "acceptance_changed"
            cv.append({"repeat": r.repeat, "route": r.route, "pair": r.pair, "max_cer": m, "relation": rel,
                       "cer_bin": "unjudgeable" if r.outcome == "unjudgeable" else
                       str(pd.cut([m], CER_BINS, right=False)[0])})
        cv = pd.DataFrame(cv)
        if len(cv):
            t = cv.groupby(["route", "cer_bin", "relation"]).size().rename("pair_repeat_rows").reset_index()
            tot = t.groupby(["route", "cer_bin"]).pair_repeat_rows.transform("sum")
            t["share_in_bin"] = t.pair_repeat_rows / tot
            t.to_csv(out / "cer_vs_verdict.csv", index=False)

    # ------------------------------------------------------------ figure data and table
    fd = summ.merge(con[["route", "language", "estimate", "lo", "hi", "p_boot", "p_holm_family5"]]
                    .rename(columns={"estimate": "diff_vs_image_pp", "lo": "diff_lo", "hi": "diff_hi"}),
                    on=["route", "language"], how="left").merge(agg, on="route", how="left")
    fd.to_csv(out / "figure_data.csv", index=False)
    (out / "figure_data_README.txt").write_text(
        "figure_data.csv: one row per route x language (language 'mean' = equal-weight mean of the three\n"
        "languages). Quality columns are percentages; denominators are all pairs of the language (N_pairs),\n"
        "unjudgeable and invalid pairs included; values are pair means over the repeats present.\n"
        "*_lo/*_hi: 95% percentile interval, snippet-cluster bootstrap. diff_vs_image_pp: K/N of the route minus\n"
        "K/N of direct image judging in percentage points (negative = worse than direct image).\n"
        "Timing columns: seconds, wall clock, per pair including both orders; s_per_1000_*: seconds for 1,000 pairs\n"
        "as measured (transcripts reused inside a repeat) and the no-cache estimate (two transcriptions per pair).\n"
        "Suggested axes: x = seconds per 1,000 pairs (log), y = K/N (%).\n")
    m_ = summ[summ.language == "mean"].set_index("route")
    c_ = con[con.language == "mean"].set_index("route")
    a_ = agg.set_index("route")
    name = {"image": "Direct image", "source": "Source text", "rapid": "RapidOCR", "easy": "EasyOCR",
            "easy_pre": "EasyOCR + preprocessing", "self": "Self-transcription",
            "self_strip": "Self-transcription, fence removed (post hoc)", "tess": "Tesseract (post hoc)"}
    L = ["% E3: quality and cost per route (Qwen3-VL-8B). Percentages; intervals are 95% cluster-bootstrap.",
         "\\begin{tabular}{lrrrrrr}", "\\hline",
         "Route & $V/N$ (\\%) & $K/V$ (\\%) & $K/N$ (\\%) & $\\Delta$ vs.\\ image (pp) & Median s/pair & s per 1,000 pairs \\\\",
         "\\hline"]
    for ro in ROUTES:
        if ro not in m_.index:
            continue
        r = m_.loc[ro]
        d = "--" if ro == "image" else (f"{c_.loc[ro].estimate:+.2f} [{c_.loc[ro].lo:+.2f}, {c_.loc[ro].hi:+.2f}]")
        L.append(f"{name[ro]} & {r.V_over_N:.2f} & {r.K_over_V:.2f} & {r.K_over_N:.2f} "
                 f"[{r.K_over_N_lo:.2f}, {r.K_over_N_hi:.2f}] & {d} & {a_.loc[ro].median_s_mean:.2f} & "
                 f"{a_.loc[ro].s_per_1000_mean:,.0f} \\\\")
    L += ["\\hline", "\\end{tabular}"]
    (out / "tables.tex").write_text("\n".join(L) + "\n")

    say("\n== equal-weight language mean ==")
    say(summ[summ.language == "mean"][["route", "N_pairs", "V_over_N", "K_over_V", "K_over_N", "K_over_N_lo",
                                       "K_over_N_hi", "random_completion", "logit_accuracy"]].round(2).to_string(index=False))
    say(con[con.language == "mean"].round(4).to_string(index=False))
    say(agg.round(3).to_string(index=False))
    if len(tq_sum):
        say(tq_sum[tq_sum.language == "all"].round(4).to_string(index=False))
    (out / "validation.log").write_text("\n".join(log) + "\n")
    print("E3_ANALYZE_DONE", flush=True)


if __name__ == "__main__":
    main()
