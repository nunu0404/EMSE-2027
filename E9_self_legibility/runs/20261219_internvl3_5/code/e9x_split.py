#!/usr/bin/env python3
"""Protocol amendment 2: split the frozen main calls file into consecutive chunk files (same lines, same order).
usage: e9x_split.py [--chunks 16]   -> calls/chunks/main_internvl3_5.cNN.jsonl, queue.txt, SHA256SUMS
Checks: the source file has its frozen SHA-256, and the chunks concatenated give the source file byte for byte."""
import argparse
import hashlib
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
SRC = RUN / "calls/main_internvl3_5.jsonl"
FROZEN = "c7fc145e92ae3f3ba611e4e3a2b7033299355e90500010e520c4b7c3c0bdbdad"
ap = argparse.ArgumentParser()
ap.add_argument("--chunks", type=int, default=16)
a = ap.parse_args()
data = SRC.read_bytes()
if hashlib.sha256(data).hexdigest() != FROZEN:
    sys.exit("SPLIT_FAIL source sha256 differs from the frozen value")
lines = data.splitlines(keepends=True)
n, k = len(lines), a.chunks
out = RUN / "calls/chunks"
out.mkdir(exist_ok=False)
bounds = [round(i * n / k) for i in range(k + 1)]
names, sums, joined = [], [], b""
for i in range(k):
    part = b"".join(lines[bounds[i]:bounds[i + 1]])
    name = f"main_internvl3_5.c{i:02d}.jsonl"
    (out / name).write_bytes(part)
    names.append(name)
    sums.append(f"{hashlib.sha256(part).hexdigest()}  {name}\n")
    joined += part
assert joined == data, "chunks do not reassemble the source file"
(out / "queue.txt").write_text("".join(x + "\n" for x in names))
(out / "SHA256SUMS").write_text("".join(sums))
print(f"SPLIT_OK calls={n} chunks={k} sizes={[bounds[i + 1] - bounds[i] for i in range(k)]}")
