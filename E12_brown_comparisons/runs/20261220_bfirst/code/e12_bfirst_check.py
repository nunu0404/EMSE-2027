#!/usr/bin/env python3
"""E12 run 20261220_bfirst: independent recount (pandas; no import of e12_analyze.py).
From the raw files and the held-out decisions, recomputes per condition and model (strict parser) AA, BB, same method,
parse failures and agreed acceptances, and compares them with analysis/<condition>/summary.csv. Also checks that the
calls of each condition differ from the main-run calls only in the prompt text and the order of the labelled blocks.
Prints E12B_CHECK_OK or E12B_CHECK_FAIL."""
import json
import sys
from pathlib import Path

import pandas as pd

RUN = Path(__file__).resolve().parents[1]
MAIN = RUN.parent / "20261218_main"
MODELS = ("qwen", "internvl3_5", "gemma4", "gemma", "qwen3")


def main() -> int:
    ok = True
    conds = [c for c in ("bfirst", "p0plus_afirst", "p0plus_bfirst") if (RUN / f"analysis/{c}/summary.csv").exists()]
    main_calls = {json.loads(l)["call_id"]: json.loads(l) for l in open(MAIN / "calls/e12_calls.jsonl")}
    held = pd.read_csv(MAIN / "private-cache/heldout.csv")[["pair", "winner"]]
    for c in conds:
        for l in open(RUN / f"calls/e12_{c}_calls.jsonl"):
            r = json.loads(l); m0 = main_calls[r["call_id"]]
            imgs = lambda x: sorted((b["path"], b["sha256"]) for b in x["content"] if b["type"] == "image")
            labels = lambda x: [b["text"] for b in x["content"][1:] if b["type"] == "text"]
            if imgs(r) != imgs(m0) or {k: r["meta"][k] for k in ("A_method", "B_method", "X", "Y", "order")} != \
                    {k: m0["meta"][k] for k in ("A_method", "B_method", "X", "Y", "order")}:
                print(f"CALL_MISMATCH {c} {r['call_id']}"); ok = False; break
            want = ["Code B image:", "Code A image:"] if c.endswith("bfirst") else ["Code A image:", "Code B image:"]
            if labels(r) != want:
                print(f"LAYOUT_MISMATCH {c} {r['call_id']}"); ok = False; break
        summ = pd.read_csv(RUN / f"analysis/{c}/summary.csv")
        for m in MODELS:
            raw = pd.read_json(RUN / f"raw/{m}__e12_{c}_calls.jsonl", lines=True)
            raw["v"] = raw["strict_choice"]
            xy = raw[raw["order"] == "XY"].set_index("pair")
            yx = raw[raw["order"] == "YX"].set_index("pair")
            d = pd.DataFrame({"v1": xy["v"], "v2": yx["v"], "X": xy["X"], "Y": xy["Y"]}).reset_index()
            d = d.merge(held, on="pair", validate="1:1")
            fail = d["v1"].isna() | d["v2"].isna()
            aa = (~fail) & (d["v1"] == "A") & (d["v2"] == "A")
            bb = (~fail) & (d["v1"] == "B") & (d["v2"] == "B")
            same = (~fail) & ~aa & ~bb
            chosen = d["X"].where(d["v1"] == "A", d["Y"])
            agreed = same & (chosen == d["winner"])
            got = {"AA": int(aa.sum()), "BB": int(bb.sum()), "same_method": int(same.sum()),
                   "parse_failure": int(fail.sum()), "agreed_accept_n": int(agreed.sum())}
            s = summ[(summ["model"] == m) & (summ["parser"] == "strict")].iloc[0]
            exp = {k: int(s[k]) for k in got}
            status = "OK" if got == exp else "MISMATCH"
            ok &= got == exp
            print(f"{c:14s} {m:12s} {status} recount={got}")
    print("E12B_CHECK_OK" if ok and conds else "E12B_CHECK_FAIL")
    return 0 if ok and conds else 1


if __name__ == "__main__":
    sys.exit(main())
