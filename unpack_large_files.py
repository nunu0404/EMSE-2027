#!/usr/bin/env python3
"""Unpack the files that the package ships gzip-compressed (every file above 8,000,000 bytes, listed in LARGE_FILES.csv;
the compressed files are in large_files/, under their package path).

  python3 unpack_large_files.py          # write each file to its place in the package and check its SHA-256
  python3 unpack_large_files.py check    # report the state of the unpacked files; writes nothing

`benchmarks/fetch_benchmarks.sh` runs the first command. A file that is already there is kept if it is the packed
file or its version with the ratings or the benchmark code restored; any other content is reported and never overwritten.
"""
import csv
import gzip
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def rows(name):
    with open(ROOT / name, newline="") as f:
        return list(csv.DictReader(f))


def main():
    if sys.argv[1:] not in ([], ["check"]):
        print(__doc__)
        return 2
    check = sys.argv[1:] == ["check"]
    restored = {(r["path"], r["original_sha256"]) for r in rows("benchmark_text/RESTORE_MANIFEST.csv")}
    restored |= {(r["path"], r["restored_sha256"]) for r in rows("benchmark_ratings/RESTORE_RATINGS.csv")}
    n = {"unpacked": 0, "present": 0, "present, code or ratings restored": 0, "missing": 0}
    changed = []
    for r in rows("LARGE_FILES.csv"):
        out = ROOT / r["path"]
        if out.is_file():
            have = sha(out)
            if have == r["sha256"]:
                n["present"] += 1
            elif (r["path"], have) in restored:
                n["present, code or ratings restored"] += 1
            else:
                changed.append(r["path"])
            continue
        if check:
            n["missing"] += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".unpacking")
        h = hashlib.sha256()
        with gzip.open(ROOT / "large_files" / (r["path"] + ".gz"), "rb") as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 22):
                h.update(chunk)
                dst.write(chunk)
        if h.hexdigest() != r["sha256"]:
            tmp.unlink()
            raise SystemExit(f"large_files/{r['path']}.gz: the unpacked file does not match the SHA-256 in LARGE_FILES.csv")
        tmp.replace(out)
        n["unpacked"] += 1
    print(", ".join(f"{v} {k}" for k, v in n.items() if v) or "nothing to do")
    for p in changed:
        print(f"differs from the shipped file: {p}")
    if changed:
        return 1
    print("UNPACK_CHECK_DONE" if check else "UNPACK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
