#!/usr/bin/env python3
"""E12 run 20261220_bfirst: label vs position table, five judges x four conditions (descriptive, no test).

Conditions: afirst_P0 (runs 20261218_main and 20261219_three_models, unchanged), bfirst_P0, afirst_P0+, bfirst_P0+
(this run). Every raw file is checked against its FROZEN record first. Per model and condition, over the 1,600 calls:
strictly parsed calls, letter-A answers and first-printed answers (each as a share of strictly parsed calls; the
first-printed label is A in A-first and B in B-first), and the pair outcomes of the analysis summaries (AA, BB, same
method, parse failure, acceptance, agreed acceptances / 800, agreement among accepted, score agreement).
Per model also: the call-level agreement of the chosen method between the two label orders (same prompt), and the
differences bfirst - afirst (per prompt) and P0+ - P0 (per order). Writes analysis/label_position_*.csv; prints
E12B_LABEL_POSITION_OK."""
import csv
import hashlib
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
MAIN = RUN.parent / "20261218_main"
THREE = RUN.parent / "20261219_three_models"
MODELS = ("qwen", "internvl3_5", "gemma4", "gemma", "qwen3")
KEYS = ("AA", "BB", "same_method", "parse_failure", "acceptance_rate", "agreed_accept_share",
        "agreement_among_accepted", "score_agreement_among_decided", "score_agree_share_all")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source(cond: str, m: str):
    """-> (raw file, frozen sha, summary.csv, first-printed letter)"""
    if cond == "afirst_P0":
        run = MAIN if m in ("qwen", "internvl3_5") else THREE
        fz = json.loads((run / "raw/FROZEN.json").read_text())["models"][m]["raw_sha256"]
        return run / f"raw/{m}__e12_calls.jsonl", fz, run / "analysis/summary.csv", "A"
    c = {"bfirst_P0": "bfirst", "afirst_P0+": "p0plus_afirst", "bfirst_P0+": "p0plus_bfirst"}[cond]
    fname = "FROZEN_bfirst.json" if c == "bfirst" else "FROZEN_p0plus_afirst_p0plus_bfirst.json"
    fz = json.loads((RUN / "raw" / fname).read_text())["conditions"][c]["models"][m]["raw_sha256"]
    return RUN / f"raw/{m}__e12_{c}_calls.jsonl", fz, RUN / f"analysis/{c}/summary.csv", "B" if c.endswith("bfirst") else "A"


def main() -> int:
    conds = ["afirst_P0", "bfirst_P0"]
    if (RUN / "raw/FROZEN_p0plus_afirst_p0plus_bfirst.json").exists():
        conds += ["afirst_P0+", "bfirst_P0+"]
    table, choice = [], {}
    for m in MODELS:
        for cond in conds:
            raw, fz, summ, first = source(cond, m)
            if sha(raw) != fz:
                print(f"E12B_LABEL_POSITION_FAIL {cond} {m}: raw differs from FROZEN")
                return 1
            rows = [json.loads(l) for l in open(raw) if l.strip()]
            assert len(rows) == 1600 and len({r["call_id"] for r in rows}) == 1600
            parsed = [r for r in rows if r["strict_choice"] in ("A", "B")]
            n = len(parsed)
            letter_a = sum(r["strict_choice"] == "A" for r in parsed)
            first_n = sum(r["strict_choice"] == first for r in parsed)
            choice[(m, cond)] = {r["call_id"]: (r["A_method"] if r["strict_choice"] == "A" else r["B_method"])
                                 for r in parsed}
            s = [r for r in csv.DictReader(open(summ, newline="")) if r["model"] == m and r["parser"] == "strict"]
            assert len(s) == 1
            table.append({"model": m, "condition": cond, "label_first": first,
                          "prompt": "P0+" if cond.endswith("+") else "P0",
                          "calls": len(rows), "strict_parsed": n, "letter_A": letter_a,
                          "letter_A_share": letter_a / n if n else None, "first_printed": first_n,
                          "first_printed_share": first_n / n if n else None,
                          **{k: s[0][k] for k in KEYS}})
    with open(RUN / "analysis/label_position_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    diffs = []
    pairs = [("bfirst_P0", "afirst_P0", "label order, P0")]
    if "afirst_P0+" in conds:
        pairs += [("bfirst_P0+", "afirst_P0+", "label order, P0+"), ("afirst_P0+", "afirst_P0", "prompt, A-first"),
                  ("bfirst_P0+", "bfirst_P0", "prompt, B-first")]
    idx = {(t["model"], t["condition"]): t for t in table}
    for m in MODELS:
        for a, b, what in pairs:
            ta, tb = idx[(m, a)], idx[(m, b)]
            ca, cb = choice[(m, a)], choice[(m, b)]
            both = set(ca) & set(cb)
            d = {"model": m, "contrast": f"{a} - {b}", "what": what,
                 "calls_parsed_in_both": len(both),
                 "same_method_chosen_share": (sum(ca[c] == cb[c] for c in both) / len(both)) if both else None}
            for k in ("letter_A_share", "first_printed_share", "acceptance_rate", "agreed_accept_share",
                      "agreement_among_accepted", "score_agree_share_all"):
                va, vb = ta[k], tb[k]
                d[k + "_diff"] = (float(va) - float(vb)) if va not in (None, "") and vb not in (None, "") else None
            for k in ("AA", "BB", "same_method", "parse_failure"):
                d[k + "_diff"] = int(ta[k]) - int(tb[k])
            diffs.append(d)
    with open(RUN / "analysis/label_position_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(diffs[0])); w.writeheader(); w.writerows(diffs)
    for t in table:
        print(f"{t['model']:12s} {t['condition']:11s} parsed {t['strict_parsed']}/1600 letterA {t['letter_A_share']:.3f} "
              f"first {t['first_printed_share']:.3f} AA {t['AA']} BB {t['BB']} same {t['same_method']} "
              f"agreed/800 {float(t['agreed_accept_share']):.3f}")
    print(f"E12B_LABEL_POSITION_OK conditions={conds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
