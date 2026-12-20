#!/usr/bin/env python3
"""Builds derived_plus/ = main raw + post hoc routes, for one joint analysis.  No inference; raw/ and raw_tess/ are only read.
pair_calls: main rows + `self_strip` rows (raw/self_strip_calls.jsonl) + `tess` rows (raw_tess); transcripts: main + tess;
manifest: sessions of both runs.  The `source` rows of the Tesseract job are written to source_repeat_in_tess_job.jsonl
(timing-drift check only)."""
import json
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]; O = RUN / "derived_plus"; O.mkdir(exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else []
main = rd(RUN / "raw/pair_calls.jsonl"); ss = rd(RUN / "raw/self_strip_calls.jsonl"); tp = rd(RUN / "raw_tess/pair_calls.jsonl")
tess = [r for r in tp if r["route"] == "tess"]; src2 = [r for r in tp if r["route"] == "source"]
wr = lambda p, rows: open(p, "w").write("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))
wr(O / "pair_calls.jsonl", main + ss + tess); wr(O / "source_repeat_in_tess_job.jsonl", src2)
wr(O / "transcripts.jsonl", rd(RUN / "raw/transcripts.jsonl") + [t for t in rd(RUN / "raw_tess/transcripts.jsonl") if t["route"] == "tess"])
m = json.loads((RUN / "raw/manifest.json").read_text()); t = RUN / "raw_tess/manifest.json"
if t.exists():
    m["sessions"] += json.loads(t.read_text())["sessions"]
(O / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
print(f"MERGE_OK main={len(main)} self_strip={len(ss)} tess={len(tess)} source_repeat={len(src2)}")
