#!/usr/bin/env python3
"""Protocol amendment 2: merge the chunk outputs into raw/internvl3_5__main_internvl3_5.jsonl, in the order of the
frozen main calls file. Each output line is copied unchanged. Stops (no output) unless every call_id of the calls file
appears exactly once across the chunk outputs and no other call_id appears.
Writes raw/internvl3_5__main_internvl3_5.merge.json (chunk files, line counts, SHA-256, devices from the manifests)."""
import hashlib
import json
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
CALLS = RUN / "calls/main_internvl3_5.jsonl"
CH = RUN / "raw_chunks"
OUT = RUN / "raw/internvl3_5__main_internvl3_5.jsonl"
if OUT.exists():
    sys.exit(f"MERGE_FAIL {OUT} exists")
order = [json.loads(x)["call_id"] for x in CALLS.read_text().splitlines()]
queue = (RUN / "calls/chunks/queue.txt").read_text().split()
by_id, chunks = {}, []
for name in queue:
    stem = name[:-len(".jsonl")]
    f = CH / f"internvl3_5__{stem}.jsonl"
    raw = f.read_bytes()
    n = 0
    for line in raw.splitlines(keepends=True):
        cid = json.loads(line)["call_id"]
        if cid in by_id:
            sys.exit(f"MERGE_FAIL duplicate call_id {cid}")
        by_id[cid] = line
        n += 1
    man = json.loads((CH / f"internvl3_5__{stem}.manifest.json").read_text())
    devs = sorted({f'{s.get("environment", {}).get("cuda_device_name")} '
                   f'({s.get("environment", {}).get("cuda_total_memory_mib")} MiB)' for s in man.get("sessions", [])})
    errs = CH / f"internvl3_5__{stem}.errors.jsonl"
    chunks.append({"chunk": name, "output": f.name, "lines": n, "sha256": hashlib.sha256(raw).hexdigest(),
                   "sessions": len(man.get("sessions", [])), "devices": devs,
                   "errors_lines": len(errs.read_text().splitlines()) if errs.exists() else 0})
if set(by_id) != set(order) or len(by_id) != len(order):
    sys.exit(f"MERGE_FAIL call_id sets differ: outputs {len(by_id)}, calls {len(order)}, "
             f"missing {len(set(order) - set(by_id))}, extra {len(set(by_id) - set(order))}")
data = b"".join(by_id[c] for c in order)
OUT.write_bytes(data)
err_lines = []
for name in queue:
    e = CH / f"internvl3_5__{name[:-len('.jsonl')]}.errors.jsonl"
    if e.exists():
        err_lines += e.read_text().splitlines(keepends=True)
if err_lines:
    (RUN / "raw/internvl3_5__main_internvl3_5.errors.jsonl").write_text("".join(err_lines))
(RUN / "raw/internvl3_5__main_internvl3_5.merge.json").write_text(json.dumps(
    {"calls_file": "calls/main_internvl3_5.jsonl", "calls": len(order), "output": "raw/" + OUT.name,
     "output_sha256": hashlib.sha256(data).hexdigest(), "chunks": chunks}, indent=2) + "\n")
print(f"MERGE_OK calls={len(order)} chunks={len(chunks)} errors_lines={len(err_lines)}")
