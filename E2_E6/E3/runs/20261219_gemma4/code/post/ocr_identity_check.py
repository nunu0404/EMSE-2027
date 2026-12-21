#!/usr/bin/env python3
"""E3 check (protocol of run 20261219_gemma4, section 5): the OCR transcripts do not depend on the judge.

For every (repeat, route, image) of the OCR routes rapid, easy, easy_pre (raw/transcripts.jsonl) and tess
(raw_tess/transcripts.jsonl), the transcript text of this run is compared byte for byte (UTF-8) with the reference run
(default 20261216_main, Qwen2.5-VL-7B). Counts identical / different / missing per route and repeat; the transcript
status (ok, empty, ...) is compared as well and reported. A difference is reported with its count and is not an error
(exit code 0, marker OCR_IDENTITY_DIFF); OCR_IDENTITY_OK only if every key exists on both sides with identical text.
The judge-dependent `self` route is not part of this check.

usage: ocr_identity_check.py [--run DIR] [--ref NAME|DIR] [--raw DIR ...] [--tess-raw DIR] [--repeats 1,2,3] [--out DIR]
  --raw       folder(s) with this run's main transcripts.jsonl (default <run>/raw); several folders are read together
              (e.g. raw_rep1 raw_rep2 before the merge, for testing)
  --tess-raw  folder with this run's Tesseract transcripts (default <run>/raw_tess)
Writes <out>/ocr_identity_counts.csv, ocr_identity_differences.csv, ocr_identity.log (default out <run>/ocr_identity).
Exit code 1 only for unreadable input or duplicate keys."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../../.."))  # package root

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
RUNS_REAL = Path(_REPRO_ROOT + "/E2_E6/E3/runs")
MAIN_OCR = ["rapid", "easy", "easy_pre"]
TESS = ["tess"]


def run_dir(x: str, base: Path) -> Path:
    """a path, or a run name next to the compared run, else in the E3 runs folder"""
    p = Path(x)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return (base / x).resolve() if (base / x).exists() else (RUNS_REAL / x).resolve()


def load(folders, routes, repeats):
    """-> {(repeat, route, snippet): (text, status)} from transcripts.jsonl of the folders; duplicate key = error."""
    d, files = {}, []
    for f in folders:
        p = Path(f) / "transcripts.jsonl"
        files.append(str(p))
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                t = json.loads(line)
                if t["route"] not in routes or t["repeat"] not in repeats:
                    continue
                k = (t["repeat"], t["route"], t["snippet"])
                if k in d:
                    sys.exit(f"OCR_IDENTITY_ERROR duplicate key {k} in {p}")
                d[k] = (t.get("text") if t.get("text") is not None else None, t.get("status"))
    return d, files


def b(x):
    return None if x is None else x.encode("utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(HERE.parents[2]))
    ap.add_argument("--ref", default="20261216_main")
    ap.add_argument("--raw", nargs="+", default=None)
    ap.add_argument("--tess-raw", default=None)
    ap.add_argument("--repeats", default="1,2,3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    ref = run_dir(a.ref, run.parent)
    reps = {int(x) for x in a.repeats.split(",") if x}
    out = Path(a.out).resolve() if a.out else run / "ocr_identity"
    for forbidden in (RUNS_REAL / "20261216_main", ref):
        if out == forbidden.resolve() or forbidden.resolve() in out.parents:
            sys.exit(f"OCR_IDENTITY_ERROR refusing to write into {forbidden}")
    raw = [Path(x).resolve() for x in a.raw] if a.raw else [run / "raw"]
    tess = Path(a.tess_raw).resolve() if a.tess_raw else run / "raw_tess"
    log = []

    def say(*x):
        s = " ".join(str(v) for v in x)
        print(s, flush=True)
        log.append(s)

    T, tf = load(raw, MAIN_OCR, reps)
    T2, tf2 = load([tess], TESS, reps)
    T.update(T2)
    R, rf = load([ref / "raw"], MAIN_OCR, reps)
    R2, rf2 = load([ref / "raw_tess"], TESS, reps)
    R.update(R2)
    say(f"this run: {tf + tf2}\nreference: {rf + rf2}\nrepeats {sorted(reps)}; keys this run {len(T)}, reference {len(R)}")

    cnt = Counter()
    diffs = []
    for k in sorted(set(T) | set(R)):
        rep, ro, sn = k
        if k not in T or k not in R:
            kind = "missing_in_run" if k not in T else "missing_in_ref"
            cnt[(ro, rep, kind)] += 1
            diffs.append({"route": ro, "repeat": rep, "snippet": sn, "kind": kind})
            continue
        (tt, ts), (rt, rs) = T[k], R[k]
        cnt[(ro, rep, "both")] += 1
        cnt[(ro, rep, "status_different")] += ts != rs
        if b(tt) == b(rt):
            cnt[(ro, rep, "identical")] += 1
            if ts != rs:
                diffs.append({"route": ro, "repeat": rep, "snippet": sn, "kind": "status_only", "status_run": ts,
                              "status_ref": rs})
            continue
        cnt[(ro, rep, "different")] += 1
        x, y = tt or "", rt or ""
        off = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        diffs.append({"route": ro, "repeat": rep, "snippet": sn, "kind": "different", "status_run": ts, "status_ref": rs,
                      "chars_run": len(x), "chars_ref": len(y), "first_diff_char": off,
                      "sha256_run": hashlib.sha256(x.encode()).hexdigest(),
                      "sha256_ref": hashlib.sha256(y.encode()).hexdigest()})

    cols = ["route", "repeat", "n_run", "n_ref", "identical", "different", "missing_in_run", "missing_in_ref",
            "status_different"]
    rows = []
    for ro in MAIN_OCR + TESS:
        for rep in sorted(reps) + ["all"]:
            g = (lambda kind: sum(v for (r_, p_, k_), v in cnt.items() if r_ == ro and k_ == kind and (rep == "all" or p_ == rep)))
            rows.append({"route": ro, "repeat": rep,
                         "n_run": g("both") + g("missing_in_ref"), "n_ref": g("both") + g("missing_in_run"),
                         "identical": g("identical"), "different": g("different"), "missing_in_run": g("missing_in_run"),
                         "missing_in_ref": g("missing_in_ref"), "status_different": g("status_different")})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ocr_identity_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    dcols = ["route", "repeat", "snippet", "kind", "status_run", "status_ref", "chars_run", "chars_ref", "first_diff_char",
             "sha256_run", "sha256_ref"]
    with open(out / "ocr_identity_differences.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dcols); w.writeheader(); w.writerows(diffs)
    say(" ".join(f"{c:>16}" for c in cols))
    for r in rows:
        say(" ".join(f"{str(r[c]):>16}" for c in cols))
    tot = {k: sum(r[k] for r in rows if r["repeat"] == "all") for k in ("identical", "different", "missing_in_run",
                                                                         "missing_in_ref", "status_different")}
    empty = [f"{r['route']}/{r['repeat']}" for r in rows if r["repeat"] != "all" and r["n_run"] + r["n_ref"] == 0]
    say(f"total: {tot}" + (f"; cells without any transcript on either side: {empty}" if empty else ""))
    ok = tot["different"] == tot["missing_in_run"] == tot["missing_in_ref"] == 0 and not empty and tot["identical"] > 0
    say("OCR_IDENTITY_OK" if ok else
        f"OCR_IDENTITY_DIFF different={tot['different']} missing_in_run={tot['missing_in_run']} "
        f"missing_in_ref={tot['missing_in_ref']} (reported, not corrected)")
    (out / "ocr_identity.log").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
