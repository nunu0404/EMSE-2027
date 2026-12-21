#!/usr/bin/env python3
"""E3 post-run chain, step 0 (read-only): the raw outputs of the run are complete before any analysis starts.
 raw/split_merge.json      (amendment G1 merge) exists; its merged_sha256 equal the files in raw/
 raw/pair_calls.jsonl      900 pairs x 6 routes x 3 repeats, unique (repeat, route, pair) keys
 raw/transcripts.jsonl     rapid, easy, easy_pre, self: 504 images x 3 repeats each, unique keys
 raw/manifest.json         every repeat 1..3 ends with a complete session (split layout: only_repeat = repeat;
                           single-job layout: the last session is complete and covers 3 repeats)
 raw/self_strip_manifest.json  finished, rows_written 2700; raw/self_strip_calls.jsonl 900 x 3 unique self_strip rows
 raw_tess/manifest.json    last session complete; pair_calls tess and source 900 x 3 each; transcripts tess 504 x 3
usage: precheck_raw.py [--run DIR]. Prints PRECHECK_OK or PRECHECK_FAIL <reasons>; exit code 1 on failure."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
N_PAIRS, N_IMAGES, REPEATS = 900, 504, (1, 2, 3)
MAIN = ["image", "source", "rapid", "easy", "easy_pre", "self"]
TRANS = ["rapid", "easy", "easy_pre", "self"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rows(p: Path):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(HERE.parents[2]))
    run = Path(ap.parse_args().run).resolve()
    fails = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg, flush=True)
        if not cond:
            fails.append(msg)

    raw, tess = run / "raw", run / "raw_tess"
    need = [raw / f for f in ("split_merge.json", "pair_calls.jsonl", "transcripts.jsonl", "manifest.json",
                              "self_strip_manifest.json", "self_strip_calls.jsonl")] + \
           [tess / f for f in ("manifest.json", "pair_calls.jsonl", "transcripts.jsonl")]
    missing = [str(p) for p in need if not p.is_file() or p.stat().st_size == 0]
    check(not missing, f"required raw files present and non-empty {missing if missing else ''}")
    if missing:
        print("PRECHECK_FAIL " + "; ".join(fails)); return 1

    sm = json.loads((raw / "split_merge.json").read_text())
    ms = sm.get("merged_sha256", {})
    check(set(ms) >= {"pair_calls.jsonl", "transcripts.jsonl", "manifest.json"} and
          all(sha(raw / f) == h for f, h in ms.items()),
          f"split_merge.json: merged_sha256 of {sorted(ms)} equal the files in raw/")
    check(sorted(sm.get("folders", {})) == ["raw_rep1", "raw_rep2", "raw_rep3"],
          f"split_merge.json: folders {sorted(sm.get('folders', {}))}")

    pc = rows(raw / "pair_calls.jsonl")
    keys = Counter((r["repeat"], r["route"], r["pair"]) for r in pc)
    want = {(rep, ro) for rep in REPEATS for ro in MAIN}
    per = Counter((r["repeat"], r["route"]) for r in pc)
    check(len(pc) == N_PAIRS * len(MAIN) * len(REPEATS) and max(keys.values()) == 1 and set(per) == want
          and all(v == N_PAIRS for v in per.values()),
          f"raw/pair_calls.jsonl: {len(pc)} rows, {len(keys)} unique keys, cells {len(per)} (want 16200 / 18 x 900)")
    tr = rows(raw / "transcripts.jsonl")
    tk = Counter((t["repeat"], t["route"], t["snippet"]) for t in tr)
    tper = Counter((t["repeat"], t["route"]) for t in tr)
    check(max(tk.values()) == 1 and set(tper) == {(rep, ro) for rep in REPEATS for ro in TRANS}
          and all(v == N_IMAGES for v in tper.values()),
          f"raw/transcripts.jsonl: {len(tr)} rows, unique {len(tk)}, cells {dict(sorted(tper.items()))}")
    man = json.loads((raw / "manifest.json").read_text())["sessions"]
    split = [s for s in man if s.get("only_repeat")]
    if split:
        last = {rep: [s for s in man if s.get("only_repeat") == rep][-1:] for rep in REPEATS}
        check(all(v and v[0].get("status") == "complete" for v in last.values()),
              f"raw/manifest.json: last session of every repeat complete ({len(man)} sessions, split layout)")
    else:
        check(man[-1].get("status") == "complete" and man[-1].get("repeats") == 3,
              f"raw/manifest.json: last session complete with 3 repeats ({len(man)} sessions, single-job layout)")

    ssm = json.loads((raw / "self_strip_manifest.json").read_text())
    ss = rows(raw / "self_strip_calls.jsonl")
    sk = Counter((r["repeat"], r["route"], r["pair"]) for r in ss)
    check(ssm.get("finished_at_utc") and ssm.get("rows_written") == N_PAIRS * 3 and len(ss) == N_PAIRS * 3
          and max(sk.values()) == 1 and {r["route"] for r in ss} == {"self_strip"},
          f"self_strip: manifest rows_written {ssm.get('rows_written')}, finished {bool(ssm.get('finished_at_utc'))}; "
          f"{len(ss)} rows, {len(sk)} unique")

    tm = json.loads((tess / "manifest.json").read_text())["sessions"]
    tp = rows(tess / "pair_calls.jsonl")
    tpk = Counter((r["repeat"], r["route"], r["pair"]) for r in tp)
    tpc = Counter((r["repeat"], r["route"]) for r in tp)
    check(tm[-1].get("status") == "complete" and max(tpk.values()) == 1 and
          set(tpc) == {(rep, ro) for rep in REPEATS for ro in ("tess", "source")} and all(v == N_PAIRS for v in tpc.values()),
          f"raw_tess: last session {tm[-1].get('status')}; pair_calls {len(tp)} rows, {len(tpk)} unique, cells {len(tpc)}")
    tt = [t for t in rows(tess / "transcripts.jsonl") if t["route"] == "tess"]
    ttc = Counter(t["repeat"] for t in tt)
    check(len({(t["repeat"], t["snippet"]) for t in tt}) == len(tt) == N_IMAGES * 3 and set(ttc) == set(REPEATS),
          f"raw_tess/transcripts.jsonl: {len(tt)} tess transcripts, per repeat {dict(sorted(ttc.items()))}")
    print("PRECHECK_OK" if not fails else "PRECHECK_FAIL " + "; ".join(fails), flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
