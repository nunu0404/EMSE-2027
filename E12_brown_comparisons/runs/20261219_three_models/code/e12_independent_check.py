#!/usr/bin/env python3
"""E12 independent recomputation (pandas; shares no code with e12_analyze.py).

1. Re-derives code.json / pairs.csv / heldout.csv by re-running the preparation script on
   the cached original CSVs in a scratch folder and compares them byte for byte.
2. Recomputes every number in analysis/summary.csv, per_participant.csv and
   leave_one_method_out.csv straight from the raw JSONL and the original decisions, and
   reports the largest deviation.
Prints INDEPENDENT_CHECK_OK when everything matches.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1]
MAIN = RUN.parent / "20261218_main"  # held-out decisions and blinded inputs of the main run (same 800 pairs)
MODELS = ("gemma4", "gemma", "qwen3")  # run 20261219_three_models; the only change from run 20261218_main


def rederive() -> bool:
    scratch = RUN / "audit/rederive"
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    for f in ("decisions.csv", "rank.csv", "methods.csv"):
        shutil.copy2(MAIN / "private-cache" / f, scratch / f)
    subprocess.run([sys.executable, "-I", str(MAIN / "code/comparisons.py"), str(scratch), "--prepare"],
                   check=True, capture_output=True)
    ok = True
    for f in ("code.json", "pairs.csv", "heldout.csv"):
        same = (scratch / f).read_bytes() == (MAIN / "private-cache" / f).read_bytes()
        print(f"rederive {f}: {'identical' if same else 'DIFFERENT'}")
        ok &= same
    same = (MAIN / "blinded_inputs/code.json").read_bytes() == (scratch / "code.json").read_bytes() and \
        (MAIN / "blinded_inputs/pairs.csv").read_bytes() == (scratch / "pairs.csv").read_bytes()
    print(f"blinded inputs equal re-derived: {same}")
    shutil.rmtree(scratch)
    return ok and same


def recompute() -> dict:
    held = pd.read_csv(MAIN / "private-cache/heldout.csv")
    pairs = pd.read_csv(MAIN / "blinded_inputs/pairs.csv").merge(held, on="pair", validate="1:1")
    out = {}
    for m in MODELS:
        raw = pd.read_json(RUN / f"raw/{m}__e12_calls.jsonl", lines=True)
        assert raw.call_id.is_unique and len(raw) == 1600
        w = raw.pivot(index="pair", columns="order",
                      values=["strict_choice", "lenient_choice", "effective_margin"])
        for parser in ("strict", "lenient"):
            d = pairs.set_index("pair").copy()
            a = w[(f"{parser}_choice", "XY")].reindex(d.index)
            b = w[(f"{parser}_choice", "YX")].reindex(d.index)
            fail = a.isna() | b.isna()
            aa = ~fail & (a == "A") & (b == "A")
            bb = ~fail & (a == "B") & (b == "B")
            same = ~fail & (a != b)
            pick = np.where(a == "A", d.X, d.Y)
            agree = same & (pick == d.winner)
            m1 = w[("effective_margin", "XY")].reindex(d.index).astype(float)
            m2 = w[("effective_margin", "YX")].reindex(d.index).astype(float)
            s = (m1 - m2) / 2
            decided = s.notna() & (s != 0)
            spick = np.where(s > 0, d.X, d.Y)
            sagree = decided & (spick == d.winner)
            d = d.assign(aa=aa, bb=bb, same=same, fail=fail, agree=agree, decided=decided,
                         sagree=sagree, avail=s.notna(), tie=s.notna() & (s == 0))

            def stats(g):
                n = len(g)
                return {"n_pairs": n, "AA": int(g.aa.sum()), "BB": int(g.bb.sum()),
                        "same_method": int(g.same.sum()), "parse_failure": int(g.fail.sum()),
                        "agreed_accept_n": int(g.agree.sum()),
                        "acceptance_rate": g.same.mean(), "agreed_accept_share": g.agree.mean(),
                        "agreement_among_accepted": g.agree.sum() / g.same.sum() if g.same.sum() else np.nan,
                        "score_available": int(g.avail.sum()), "score_ties": int(g.tie.sum()),
                        "score_decided": int(g.decided.sum()), "score_agree_n": int(g.sagree.sum()),
                        "score_agreement_among_decided": g.sagree.sum() / g.decided.sum() if g.decided.sum() else np.nan,
                        "score_agree_share_all": g.sagree.mean()}
            out[(m, parser, "all")] = stats(d)
            for j, g in d.groupby("judge"):
                out[(m, parser, f"judge={j}")] = stats(g)
            for meth in sorted(set(d.X) | set(d.Y)):
                out[(m, parser, f"lomo={meth}")] = stats(d[(d.X != meth) & (d.Y != meth)])
    return out


def compare(ref: dict) -> float:
    a = RUN / "analysis"
    sources = [(pd.read_csv(a / "summary.csv"), lambda r: "all"),
               (pd.read_csv(a / "per_participant.csv"), lambda r: f"judge={r.judge}"),
               (pd.read_csv(a / "leave_one_method_out.csv"), lambda r: f"lomo={r.left_out_method}")]
    worst, checked = 0.0, 0
    for df, keyf in sources:
        for r in df.itertuples(index=False):
            mine = ref[(r.model, r.parser, keyf(r))]
            for k, v in mine.items():
                theirs = getattr(r, k)
                if pd.isna(v) and pd.isna(theirs):
                    continue
                dev = abs(float(v) - float(theirs))
                worst = max(worst, dev)
                checked += 1
                if dev > 1e-12:
                    print(f"MISMATCH {r.model} {r.parser} {keyf(r)} {k}: {theirs} vs {v}")
    print(f"compared {checked} numbers; max abs deviation {worst:.3g}")
    return worst


def main() -> int:
    ok = rederive()
    worst = compare(recompute())
    if ok and worst <= 1e-12:
        print("INDEPENDENT_CHECK_OK")
        return 0
    print("INDEPENDENT_CHECK_FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
