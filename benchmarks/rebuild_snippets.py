#!/usr/bin/env python3
"""Rebuild the raw_code of the benchmark snippets from the public archives.

Usage:
    python rebuild_snippets.py <downloads_dir> <locator_csv> <out_csv>

<downloads_dir> holds the downloaded benchmark archives (DatasetBW.zip,
DatasetDorn.zip, Dataset.zip). <locator_csv> is snippet_locator.csv
(columns rq0_id, archive, entry, raw_code_sha256, ...). <out_csv> receives
two columns: rq0_id and raw_code.

Each snippet is the archive entry decoded as UTF-8 with line endings
normalized to "\\n" (CRLF and lone CR become LF). Nothing else is changed:
leading and trailing whitespace and blank lines are kept as in the archive.

The script checks the SHA-256 of every archive it reads and of every rebuilt
snippet (UTF-8 bytes of raw_code), and exits with status 1 on any mismatch.
Only the standard library is used.
"""

import csv
import hashlib
import sys
import zipfile
from pathlib import Path

# SHA-256 of the archives as published. sergeyuk_readability.zip is listed for
# completeness; no snippet in the locator table comes from it.
ARCHIVE_SHA256 = {
    "DatasetBW.zip": "27eb445ba407b2ae5582d63e6072ad00072bfb96365562769b0724fa14485ece",
    "DatasetDorn.zip": "56df86ae823f2a8953b84e5dd143d0058a1239ce4cfac7764efd48ba8e439346",
    "Dataset.zip": "8239ee0809cb9e95182bb019401b105ebd566b0dedfa707309753058d817d7ed",
    "sergeyuk_readability.zip": "4db79308fd6bf6f48b76d7b7f6a6cf55d58d61c733e41a627d581fce94be74d4",
}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(data):
    text = data.decode("utf-8")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def fail(message):
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    downloads = Path(sys.argv[1])
    locator_path = Path(sys.argv[2])
    out_path = Path(sys.argv[3])

    with open(locator_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        fail(f"{locator_path} has no rows")
    ids = [row["rq0_id"] for row in rows]
    if len(set(ids)) != len(ids):
        fail("duplicate rq0_id in locator table")

    # Check every archive the table needs before reading any entry.
    archives = {}
    for name in sorted({row["archive"] for row in rows}):
        if name not in ARCHIVE_SHA256:
            fail(f"unknown archive {name}")
        path = downloads / name
        if not path.is_file():
            fail(f"missing archive {path}")
        actual = file_sha256(path)
        if actual != ARCHIVE_SHA256[name]:
            fail(f"SHA-256 mismatch for {name}: expected {ARCHIVE_SHA256[name]}, got {actual}")
        print(f"archive ok: {name} {actual}")
        archives[name] = zipfile.ZipFile(path)

    output = []
    bad = []
    for row in rows:
        archive = archives[row["archive"]]
        try:
            data = archive.read(row["entry"])
        except KeyError:
            bad.append(f"{row['rq0_id']}: entry {row['entry']} not in {row['archive']}")
            continue
        try:
            code = normalize(data)
        except UnicodeDecodeError as error:
            bad.append(f"{row['rq0_id']}: {row['entry']} is not valid UTF-8 ({error})")
            continue
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if digest != row["raw_code_sha256"]:
            bad.append(f"{row['rq0_id']}: sha256 {digest} != expected {row['raw_code_sha256']}")
            continue
        output.append((row["rq0_id"], code))

    if bad:
        for line in bad:
            print(f"MISMATCH {line}", file=sys.stderr)
        fail(f"{len(bad)} of {len(rows)} snippets could not be rebuilt")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["rq0_id", "raw_code"])
        writer.writerows(output)
    print(f"REBUILD_OK {len(output)} snippets -> {out_path}")


if __name__ == "__main__":
    main()
