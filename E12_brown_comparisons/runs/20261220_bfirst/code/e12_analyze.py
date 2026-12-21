#!/usr/bin/env python3
"""E12 evaluation (run only after e12_freeze.py).

1. Verifies raw/FROZEN.json against the raw files; refuses to read heldout.csv otherwise.
2. Per model and parser (strict primary, lenient sensitivity): AA / BB / same method /
   parse failure per pair (sum must be 800), acceptance, agreed acceptances, agreement
   among accepted pairs, two-direction score-mean agreement.
3. Per participant (20) and leave-one-method-out (80) recomputations; no test or interval
   that treats the 800 decisions as independent.
Outputs in analysis/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
MAIN = RUN.parent / "20261218_main"  # held-out decisions and blinded inputs of the main run (same 800 pairs)
COND = sys.argv[1]  # run 20261220_bfirst: one condition per call (bfirst | p0plus_afirst | p0plus_bfirst)
OUT = RUN / "analysis" / COND
FROZEN = {"bfirst": "FROZEN_bfirst.json", "p0plus_afirst": "FROZEN_p0plus_afirst_p0plus_bfirst.json",
          "p0plus_bfirst": "FROZEN_p0plus_afirst_p0plus_bfirst.json"}
MODELS = ("qwen", "internvl3_5", "gemma4", "gemma", "qwen3")  # run 20261220_bfirst: the five judges
PARSERS = ("strict", "lenient")
METRICS = ("acceptance_rate", "agreed_accept_share", "agreement_among_accepted",
           "score_agreement_among_decided", "score_agree_share_all")
LOG = []


def log(msg: str):
    print(msg, flush=True)
    LOG.append(msg)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(n, d):
    return n / d if d else None


def load_raw(model: str) -> dict:
    rows = [json.loads(l) for l in open(RUN / f"raw/{model}__e12_{COND}_calls.jsonl") if l.strip()]
    return {r["call_id"]: r for r in rows}


def pair_outcome(xy: dict, yx: dict, parser: str, x: str, y: str, winner: str) -> dict:
    key = f"{parser}_choice"
    v1, v2 = xy[key], yx[key]
    if v1 is None or v2 is None:
        cat, choice = "parse_failure", None
    elif v1 == "A" and v2 == "A":
        cat, choice = "AA", None
    elif v1 == "B" and v2 == "B":
        cat, choice = "BB", None
    else:
        cat, choice = "same_method", (x if v1 == "A" else y)
    m1, m2 = xy.get("effective_margin"), yx.get("effective_margin")
    score = None if (m1 is None or m2 is None) else (m1 - m2) / 2.0
    score_choice = None if score is None or score == 0 else (x if score > 0 else y)
    return {"v_XY": v1, "v_YX": v2, "category": cat, "model_choice": choice,
            "agree": (choice == winner) if choice else None,
            "margin_XY": m1, "margin_YX": m2, "score_mean": score,
            "score_status": "unavailable" if score is None else ("tie" if score == 0 else "decided"),
            "score_choice": score_choice,
            "score_agree": (score_choice == winner) if score_choice else None}


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    cats = {c: sum(r["category"] == c for r in rows) for c in ("AA", "BB", "same_method", "parse_failure")}
    agreed = sum(r["agree"] is True for r in rows)
    dec = [r for r in rows if r["score_status"] == "decided"]
    sagree = sum(r["score_agree"] is True for r in dec)
    return {
        "n_pairs": n, **cats, "sum_check": sum(cats.values()),
        "agreed_accept_n": agreed,
        "acceptance_rate": ratio(cats["same_method"], n),
        "agreed_accept_share": ratio(agreed, n),
        "agreement_among_accepted": ratio(agreed, cats["same_method"]),
        "score_available": sum(r["score_status"] != "unavailable" for r in rows),
        "score_ties": sum(r["score_status"] == "tie" for r in rows),
        "score_decided": len(dec), "score_agree_n": sagree,
        "score_agreement_among_decided": ratio(sagree, len(dec)),
        "score_agree_share_all": ratio(sagree, n),
    }


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((RUN / "raw" / FROZEN[COND]).read_text())
    frozen["models"] = frozen["conditions"][COND]["models"]
    for m in MODELS:
        actual = sha(RUN / f"raw/{m}__e12_{COND}_calls.jsonl")
        if actual != frozen["models"][m]["raw_sha256"]:
            log(f"ABORT raw file of {m} differs from FROZEN.json; heldout.csv not read")
            return 1
    log(f"FROZEN.json verified (frozen_at {frozen['frozen_at_utc']}, gpu {frozen['gpu']}); "
        "reading heldout.csv now")
    pairs = list(csv.DictReader(open(MAIN / "blinded_inputs/pairs.csv", newline="")))
    held = {r["pair"]: r for r in csv.DictReader(open(MAIN / "private-cache/heldout.csv", newline=""))}
    assert len(pairs) == 800 and set(held) == {p["pair"] for p in pairs}
    for p in pairs:
        assert held[p["pair"]]["winner"] in (p["X"], p["Y"])
    judges = sorted({h["judge"] for h in held.values()})
    assert len(judges) == 20
    log(f"heldout: 800 pairs, winners all in {{X, Y}}, {len(judges)} participants")

    per_call, pair_rows, summary, per_part, spread, lomo, lomo_range = [], [], [], [], [], [], []
    for m in MODELS:
        raw = load_raw(m)
        man = json.loads((RUN / f"raw/{m}__e12_{COND}_calls.manifest.json").read_text())
        revs = {s["model_revision"] for s in man["sessions"]}
        assert len(revs) == 1
        revision = next(iter(revs))
        for cid in sorted(raw):
            r = raw[cid]
            chosen = None
            if r["strict_choice"]:
                chosen = r["A_method"] if r["strict_choice"] == "A" else r["B_method"]
            per_call.append({
                "condition": COND, "model": m, "model_id": man["sessions"][0]["model_id"], "model_revision": revision,
                "call_id": cid, "pair": r["pair"], "order": r["order"], "X": r["X"], "Y": r["Y"],
                "A_method": r["A_method"], "B_method": r["B_method"], "raw_output": r["raw_output"],
                "score_A": r.get("effective_logit_A"), "score_B": r.get("effective_logit_B"),
                "score_margin_A_minus_B": r.get("effective_margin"),
                "score_source": r.get("effective_logit_source"),
                "strict_choice": r["strict_choice"], "lenient_choice": r["lenient_choice"],
                "strict_parsed": r["strict_choice"] is not None,
                "chosen_method_strict": chosen, "gen_tokens": r["gen_tokens"],
                "reached_max_new_tokens": r["reached_max_new_tokens"],
                "latency_s": r["latency_s"], "session_id": r["session_id"],
                "created_at_utc": r["created_at_utc"]})
        for parser in PARSERS:
            rows = []
            for p in pairs:
                h = held[p["pair"]]
                o = pair_outcome(raw[f"{p['pair']}|XY"], raw[f"{p['pair']}|YX"], parser,
                                 p["X"], p["Y"], h["winner"])
                rows.append({"condition": COND, "model": m, "parser": parser, "pair": p["pair"], "judge": h["judge"],
                             "X": p["X"], "Y": p["Y"], "human_winner": h["winner"], **o})
            pair_rows += rows
            s = metrics(rows)
            if s["sum_check"] != 800:
                log(f"ABORT {m} {parser}: AA+BB+same+fail = {s['sum_check']} != 800")
                return 1
            calls = [raw[c] for c in raw]
            key = f"{parser}_choice"
            pf = [r for r in rows if r["category"] == "parse_failure"]
            s.update({
                "calls_A": sum(c[key] == "A" for c in calls), "calls_B": sum(c[key] == "B" for c in calls),
                "calls_unparsed": sum(c[key] is None for c in calls),
                "parse_fail_XY_only": sum(r["v_XY"] is None and r["v_YX"] is not None for r in pf),
                "parse_fail_YX_only": sum(r["v_YX"] is None and r["v_XY"] is not None for r in pf),
                "parse_fail_both": sum(r["v_XY"] is None and r["v_YX"] is None for r in pf)})
            summary.append({"condition": COND, "model": m, "parser": parser, **s})
            log(f"{m:12s} {parser:7s} AA={s['AA']} BB={s['BB']} same={s['same_method']} "
                f"fail={s['parse_failure']} (sum {s['sum_check']}); accept {s['same_method']}/800; "
                f"agreed {s['agreed_accept_n']}/800; among accepted {s['agreed_accept_n']}/{s['same_method']}; "
                f"score {s['score_agree_n']}/{s['score_decided']} decided "
                f"(unavailable {800 - s['score_available']}, ties {s['score_ties']})")
            parts = []
            for j in judges:
                pm = metrics([r for r in rows if r["judge"] == j])
                parts.append(pm)
                per_part.append({"model": m, "parser": parser, "judge": j, **pm})
            for k in METRICS:
                vals = [p[k] for p in parts if p[k] is not None]
                spread.append({"model": m, "parser": parser, "metric": k, "participants_with_value": len(vals),
                               "min": min(vals) if vals else None,
                               "median": st.median(vals) if vals else None,
                               "max": max(vals) if vals else None, "all_pairs": s[k]})
            methods = sorted({p["X"] for p in pairs} | {p["Y"] for p in pairs})
            loo = []
            for meth in methods:
                sub = [r for r in rows if meth not in (r["X"], r["Y"])]
                lm = metrics(sub)
                loo.append(lm)
                lomo.append({"model": m, "parser": parser, "left_out_method": meth, **lm})
            for k in METRICS:
                vals = [x[k] for x in loo if x[k] is not None]
                lomo_range.append({"model": m, "parser": parser, "metric": k, "all_pairs": s[k],
                                   "lomo_min": min(vals), "lomo_max": max(vals),
                                   "pairs_left_min": min(x["n_pairs"] for x in loo),
                                   "pairs_left_max": max(x["n_pairs"] for x in loo)})
    write_csv(OUT / "per_call.csv", per_call)
    write_csv(OUT / "pair_outcomes.csv", pair_rows)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "per_participant.csv", per_part)
    write_csv(OUT / "per_participant_spread.csv", spread)
    write_csv(OUT / "leave_one_method_out.csv", lomo)
    write_csv(OUT / "leave_one_method_out_range.csv", lomo_range)
    log(f"written per_call={len(per_call)} pair_outcomes={len(pair_rows)} per_participant={len(per_part)} "
        f"lomo={len(lomo)}")
    log("E12_ANALYZE_OK")
    (OUT / "validation.log").write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
