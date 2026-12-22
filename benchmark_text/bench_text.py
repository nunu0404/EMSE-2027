#!/usr/bin/env python3
"""Restore benchmark-derived text in the package from the rebuilt benchmark snippets.

The package does not redistribute benchmark source code. Every text value that contains code from a benchmark
snippet (prompts with source code, model transcriptions of code images, the `raw_code` column of the snippet table)
is shipped in an encoded form: literal text that is not benchmark code is kept, and each piece of benchmark code is
replaced by a reference (snippet id, start, end) into that snippet's `raw_code`. Given the rebuilt snippets, this
script writes the original files back, byte for byte, and checks each file against its recorded SHA-256.

  bench_text.py restore <package root> <snippets csv with rq0_id,raw_code>   # restore all files in RESTORE_MANIFEST.csv
  bench_text.py check   <package root>                                       # report which files are encoded/restored

Encoded value (JSON):  {"$bench_text_v1": {"refs": [<rq0_id>, ...], "ops": [<literal str> | [ref index, start, end]],
                        "n": <length>, "sha256": <sha256 of the original value>}}
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

KEY = "$bench_text_v1"
MANIFEST = "benchmark_text/RESTORE_MANIFEST.csv"
# json.dumps settings used by the writers of the original files (index stored per line in the manifest)
STYLES = [dict(ensure_ascii=True), dict(ensure_ascii=False),
          dict(ensure_ascii=True, separators=(",", ":")), dict(ensure_ascii=False, separators=(",", ":"))]
csv.field_size_limit(1 << 30)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_value(enc: dict, code: dict[str, str]) -> str:
    refs = enc["refs"]
    out = []
    for op in enc["ops"]:
        if isinstance(op, str):
            out.append(op)
        else:
            i, a, b = op
            out.append(code[refs[i]][a:b])
    text = "".join(out)
    if len(text) != enc["n"] or sha256(text) != enc["sha256"]:
        raise ValueError("restored value does not match its recorded hash")
    return text


def decode_obj(o, code):
    if isinstance(o, dict):
        if len(o) == 1 and KEY in o:
            return decode_value(o[KEY], code)
        return {k: decode_obj(v, code) for k, v in o.items()}
    if isinstance(o, list):
        return [decode_obj(x, code) for x in o]
    return o


def decode_cell(cell: str, code) -> str:
    if cell.startswith('{"' + KEY + '"'):
        return decode_value(json.loads(cell)[KEY], code)
    return cell


def restore_text(shipped: str, fmt: str, info: dict, code) -> str:
    if fmt == "jsonl":
        styles = info.get("styles", {})
        lines = shipped.split("\n")
        for i, ln in enumerate(lines):
            if KEY in ln:
                st = STYLES[styles.get(str(i), info.get("style", 0))]
                lines[i] = json.dumps(decode_obj(json.loads(ln), code), **st)
        return "\n".join(lines)
    if fmt == "csv":
        rows = list(csv.reader(io.StringIO(shipped, newline="")))
        buf = io.StringIO(newline="")
        w = csv.writer(buf, lineterminator=info["lineterminator"])
        for r in rows:
            w.writerow([decode_cell(c, code) for c in r])
        return buf.getvalue()
    if fmt == "csv_column":  # a column holding the snippet's whole raw_code was removed; put it back
        rows = list(csv.reader(io.StringIO(shipped, newline="")))
        key = rows[0].index(info["key"])
        buf = io.StringIO(newline="")
        w = csv.writer(buf, lineterminator=info["lineterminator"])
        for j, r in enumerate(rows):
            r = list(r)
            r.insert(info["index"], info["column"] if j == 0 else code[r[key]])
            w.writerow(r)
        return buf.getvalue()
    if fmt == "text":
        return decode_value(json.loads(shipped)[KEY], code)
    raise ValueError(fmt)


def load_code(path: Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["rq0_id"]: r["raw_code"] for r in csv.DictReader(f)}


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("restore", "check"):
        print(__doc__)
        return 2
    root = Path(sys.argv[2])
    with open(root / MANIFEST, newline="") as f:
        entries = list(csv.DictReader(f))
    code = load_code(Path(sys.argv[3])) if sys.argv[1] == "restore" else None
    n_done = n_new = 0
    for e in entries:
        p = root / e["path"]
        if code is None and not p.exists():  # still packed in large_files/
            continue
        data = p.read_bytes()
        h = hashlib.sha256(data).hexdigest()
        if h == e["original_sha256"]:
            n_done += 1
            continue
        if code is None:
            continue
        if h != e["shipped_sha256"]:
            raise SystemExit(f"{e['path']}: neither the encoded nor the original file (modified, or its ratings are not "
                             "restored yet: run benchmarks/fetch_benchmarks.sh)")
        text = restore_text(data.decode("utf-8"), e["format"], json.loads(e["info"]), code)
        out = text.encode("utf-8")
        if hashlib.sha256(out).hexdigest() != e["original_sha256"]:
            raise SystemExit(f"{e['path']}: restored file does not match the recorded SHA-256")
        tmp = p.with_name(p.name + ".restoring")
        tmp.write_bytes(out)
        tmp.replace(p)
        n_new += 1
    if sys.argv[1] == "check":
        print(f"{len(entries)} encoded files: {n_done} restored, {len(entries) - n_done} still encoded")
        return 0
    print(f"restored {n_new}, already restored {n_done}, total {len(entries)}")
    print("RESTORE_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
