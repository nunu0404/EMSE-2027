#!/usr/bin/env python3
"""Amendment G1: merge the per-repeat outputs raw_rep1/, raw_rep2/, raw_rep3/ into raw/ in the layout the single-job
runner would have written: pair_calls.jsonl, transcripts.jsonl and errors.jsonl are the per-repeat files concatenated
in repeat order (lines byte-copied); manifest.json holds every session of the three folders in repeat order (the
analysis already reads all sessions of a manifest). Checks before writing anything: raw/ holds no run file; in every
folder the last session is complete, every row and transcript carries that folder's repeat, the (repeat, route, pair)
keys are unique and there are exactly n_pairs x routes of them. Writes raw/split_merge.json. Prints E3Q_MERGE_OK."""
import hashlib
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
RAW = R / "raw"
FILES = ("pair_calls.jsonl", "transcripts.jsonl", "errors.jsonl")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fail(msg: str):
    print(f"E3Q_MERGE_FAIL {msg}")
    sys.exit(1)


RAW.mkdir(exist_ok=True)
if any((RAW / f).exists() for f in FILES + ("manifest.json",)):
    fail("raw/ already holds run files")
sessions, report, buf = [], {"folders": {}}, {f: [] for f in FILES}
for rep in (1, 2, 3):
    d = R / f"raw_rep{rep}"
    man = json.loads((d / "manifest.json").read_text())
    last = man["sessions"][-1]
    if last.get("status") != "complete" or last.get("only_repeat") != rep:
        fail(f"{d.name}: last session not complete for repeat {rep}")
    lines = (d / "pair_calls.jsonl").read_bytes().splitlines(keepends=True)
    rows = [json.loads(x) for x in lines if x.strip()]
    keys = {(r["repeat"], r["route"], r["pair"]) for r in rows}
    want = last["n_pairs"] * len(set().union(*(s["routes"] for s in man["sessions"])))  # amendment Q1: routes of all sessions
    if any(r["repeat"] != rep for r in rows) or len(keys) != len(rows) or len(rows) != want:
        fail(f"{d.name}: {len(rows)} rows, {len(keys)} unique keys, expected {want}, all repeat {rep}")
    tl = (d / "transcripts.jsonl").read_bytes().splitlines(keepends=True) if (d / "transcripts.jsonl").exists() else []
    if any(json.loads(x)["repeat"] != rep for x in tl if x.strip()):
        fail(f"{d.name}: transcript with another repeat")
    el = (d / "errors.jsonl").read_bytes().splitlines(keepends=True) if (d / "errors.jsonl").exists() else []
    buf["pair_calls.jsonl"] += lines
    buf["transcripts.jsonl"] += tl
    buf["errors.jsonl"] += el
    sessions += man["sessions"]
    report["folders"][d.name] = {"sessions": [s["session_id"] for s in man["sessions"]], "pair_rows": len(rows),
                                 "transcript_rows": len(tl), "error_rows": len(el),
                                 "sha256": {f: sha(d / f) for f in FILES + ("manifest.json",) if (d / f).exists()}}
for f, lines in buf.items():
    if lines or f != "errors.jsonl":
        (RAW / f).write_bytes(b"".join(lines))
(RAW / "manifest.json").write_text(json.dumps({"sessions": sessions}, indent=2) + "\n")
report["merged_sha256"] = {f: sha(RAW / f) for f in FILES + ("manifest.json",) if (RAW / f).exists()}
(RAW / "split_merge.json").write_text(json.dumps(report, indent=1) + "\n")
print(f"E3Q_MERGE_OK pair_rows={len(buf['pair_calls.jsonl'])} sessions={len(sessions)}")
