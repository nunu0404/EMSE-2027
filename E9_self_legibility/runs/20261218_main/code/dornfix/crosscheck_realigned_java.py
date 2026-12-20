#!/usr/bin/env python3
"""DORNFIX cross-check of the corrected Java cells (which have no archive reference) against the stage-1
re-scoring of the realignment (results/dorn_java_realign/tables/rq2_all_metrics_realigned.csv, written by other
code from the same archived raw calls): there E = 100 * correct / n and S = 100 * (1 - accepted / n) over the kept
Java pairs (n = 938). Columns Ref (baseline) and Blur1/2/4 (a_val = blurred value).
usage: crosscheck_realigned_java.py <analysis_dornfix dir>     Prints OCT_CROSSCHECK_OK."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import sys
from pathlib import Path
import pandas as pd
A = Path(sys.argv[1])
oc = pd.read_csv(_REPRO_ROOT + "/results/dorn_java_realign/tables/rq2_all_metrics_realigned.csv")
oc = oc[(oc.scheme == "new") & (oc.language == "java") & oc.metric.isin(["E", "S"])]
COL = {0: "Ref", 1: "Blur1", 2: "Blur2", 4: "Blur4"}
chk = pd.read_csv(A / "archived_totals_check.csv"); chk = chk[chk.language == "java"]
rows, ok = [], True
for r in chk.itertuples():
    def val(met):
        x = oc[(oc.judge == r.model) & (oc.metric == met) & (oc.col == COL[r.sigma_px])]; assert len(x) == 1, (r.model, met, r.sigma_px)
        x = x.iloc[0]; assert x.n_new == r.n
        return x.new_exact if COL[r.sigma_px] == "Ref" else x.a_val
    c = val("E") * r.n / 100; acc = r.n * (1 - val("S") / 100)
    good = abs(c - round(c)) < 1e-6 and abs(acc - round(acc)) < 1e-6 and round(c) == r.correct and round(acc) == r.accepted
    ok &= good
    rows.append({"model": r.model, "sigma_px": r.sigma_px, "language": "java", "n": r.n, "accepted": r.accepted, "correct": r.correct,
                 "october_accepted": round(acc), "october_correct": round(c), "match": good})
out = pd.DataFrame(rows); out.to_csv(A / "crosscheck_realigned_java.csv", index=False); print(out.to_string(index=False))
assert len(out) == 8
print("OCT_CROSSCHECK_OK" if ok else "OCT_CROSSCHECK_FAIL")
