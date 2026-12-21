#!/usr/bin/env python3
"""E3 check (protocol of run 20261219_gemma4, section 6): the source-feature forest is not refitted on transcripts, so
its predictions from the source and from OCR transcripts must equal those of the reference run (default 20261216_main,
Qwen2.5-VL-7B) wherever the input text is the same.

For each forest output folder (forest, forest_plus, and the dornfix refits forest_dornfix_original,
forest_plus_dornfix_original, forest_dornfix, forest_plus_dornfix) snippet_predictions.csv of this run is joined with
the reference run's on (repeat, route, variant, snippet):
  - `source` rows (features from the raw code) must agree within 1e-12 (NaN = NaN), as must language, fold and status;
  - OCR rows (rapid, easy, easy_pre, tess) must agree wherever this run's transcript is byte-identical to the reference
    run's (raw/ and raw_tess/ transcripts); rows with a different transcript are counted and reported, not required;
  - `self` rows (judge-dependent transcripts) are not compared.
Wall-clock columns (t_features_s, t_predict_s) are never compared. Tolerance 1e-12 as in dornfix_rf_compare.py: the
forest predicts with n_jobs=-1, and its scores of one snippet already differ by ~2e-15 between repeats.
usage: forest_vs_reference_check.py [--run DIR] [--ref NAME|DIR] [--folders f1 f2 ...] [--out DIR]
Writes <out>/forest_vs_reference.csv and .log (default out <run>/forest_vs_<ref name>); prints FOREST_REF_OK or
FOREST_REF_FAIL."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../../.."))  # package root

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
RUNS_REAL = Path(_REPRO_ROOT + "/E2_E6/E3/runs")
FOLDERS = ["forest", "forest_plus", "forest_dornfix_original", "forest_plus_dornfix_original", "forest_dornfix",
           "forest_plus_dornfix"]
OCR = ["rapid", "easy", "easy_pre", "tess"]
TOL = 1e-12
KEY = ["repeat", "route", "variant", "snippet"]


def run_dir(x: str, base: Path) -> Path:
    """a path, or a run name next to the compared run, else in the E3 runs folder"""
    p = Path(x)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return (base / x).resolve() if (base / x).exists() else (RUNS_REAL / x).resolve()


def texts(run: Path) -> dict:
    d = {}
    for f in (run / "raw/transcripts.jsonl", run / "raw_tess/transcripts.jsonl"):
        for line in open(f, encoding="utf-8"):
            t = json.loads(line)
            if t["route"] in OCR:
                d[(t["repeat"], t["route"], t["snippet"])] = t.get("text")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(HERE.parents[2]))
    ap.add_argument("--ref", default="20261216_main")
    ap.add_argument("--folders", nargs="+", default=FOLDERS)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    ref = run_dir(a.ref, run.parent)
    out = Path(a.out).resolve() if a.out else run / f"forest_vs_{ref.name}"
    for forbidden in (RUNS_REAL / "20261216_main", ref):
        if out == forbidden.resolve() or forbidden.resolve() in out.parents:
            sys.exit(f"FOREST_REF_FAIL refusing to write into {forbidden}")
    log, fails, rows = [], [], []

    def say(s):
        print(s, flush=True)
        log.append(s)

    tr, tf = texts(run), texts(ref)
    same_text = {k for k in tr if k in tf and tr[k] == tf[k]}
    say(f"run {run}\nref {ref}\nOCR transcripts: run {len(tr)}, ref {len(tf)}, byte-identical {len(same_text)}")
    for fo in a.folders:
        p, q = run / fo / "snippet_predictions.csv", ref / fo / "snippet_predictions.csv"
        if not p.exists() or not q.exists():
            fails.append(f"{fo} missing"); say(f"FAIL {fo}: snippet_predictions.csv missing in {'run' if not p.exists() else 'ref'}")
            continue
        A, B = pd.read_csv(p), pd.read_csv(q)
        A, B = A[A.route != "self"], B[B.route != "self"]
        m = A.merge(B, on=KEY, how="outer", suffixes=("", "_ref"), indicator=True)
        only = m[m._merge != "both"]
        m = m[m._merge == "both"]
        k3 = list(zip(m.repeat, m.route, m.snippet))
        src = (m.route == "source").to_numpy()
        same = np.array([s or (k in same_text) for s, k in zip(src, k3)])
        x, y = m.predicted_score.to_numpy(float), m.predicted_score_ref.to_numpy(float)
        nan_ok = np.isnan(x) == np.isnan(y)
        dev = np.where(np.isnan(x) & np.isnan(y), 0.0, np.abs(x - y))
        dev = np.where(nan_ok, dev, np.inf)
        meta_ok = ((m.language == m.language_ref) & (m.fold == m.fold_ref) & (m.status == m.status_ref)).to_numpy()
        req = same
        bad = int(((dev > TOL) | ~meta_ok)[req].sum())
        r = {"folder": fo, "rows_compared": len(m), "rows_only_one_side": len(only),
             "source_rows": int(src.sum()), "ocr_rows_same_transcript": int((same & ~src).sum()),
             "ocr_rows_other_transcript": int((~same).sum()),
             "max_abs_dev_required": float(dev[req].max(initial=0.0)), "required_rows_failing": bad,
             "other_transcript_rows_with_different_prediction": int(((dev > TOL) | ~meta_ok)[~same].sum())}
        rows.append(r)
        ok = bad == 0 and len(only) == 0
        if not ok:
            fails.append(fo)
        say(f"{'ok  ' if ok else 'FAIL'} {fo}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                                         for k, v in r.items() if k != "folder"))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "forest_vs_reference.csv", index=False)
    say("self route rows are not compared (transcripts depend on the judge)")
    say("FOREST_REF_OK" if not fails else f"FOREST_REF_FAIL {fails}")
    (out / "forest_vs_reference.log").write_text("\n".join(log) + "\n")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
