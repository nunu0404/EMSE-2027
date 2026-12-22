#!/usr/bin/env python3
"""Rebuild the reader ratings of the benchmarks from the publishers' archives and put them back into the package.

The package does not redistribute the ratings of Buse and Weimer, Dorn, or Scalabrino et al. Every cell that held a mean rating, a
standardised score or a score difference of a pair is shipped as a reference that names the value but does not contain it:

  <r:KIND:SNIPPET>            a value of one snippet
  <r:aKIND:SNIPPET:SNIPPET>   absolute difference of two snippets (dKIND: first minus second)
  a last field such as :+1    the stored number is that many floating-point steps away from the value computed here (the original
                              files were written by programs that add in another order)

KIND (computed from the rating matrices in the archives; blank and non-numeric cells are skipped):
  m   mean rating of the snippet            n, x  smallest and largest rating        v  sd of the ratings (n - 1), w  sd (n)
  z   mean standardised within its rating pool: the study's Java snippets of each benchmark (Buse 99, Dorn 90, Scalabrino 124); for
      Python and CUDA all 360 snippets of Dorn
  s   mean standardised within benchmark and language           q  mean scaled to 0-1 within its rating pool
  y   mean standardised over all 360 snippets of Dorn                          c  absolute change of z by the corrected mapping
  M, Z, Q, N, X  as m, z, q, n, x with the first, misaligned mapping of the Dorn Java snippets (column of the preceding snippet)

  ratings.py build   <downloads folder> <snippet_locator.csv> <ratings.csv>   # one row per snippet: all values above
  ratings.py restore <package root> <ratings.csv>                             # write all files of RESTORE_RATINGS.csv back
  ratings.py check   <package root>                                           # report which files are restored

Python standard library only. Sums are correctly rounded (math.fsum), so the values do not depend on the Python version."""
import csv, hashlib, io, math, re, struct, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
csv.field_size_limit(1 << 30); MANIFEST = "benchmark_ratings/RESTORE_RATINGS.csv"; TOKEN = re.compile(r"<r:([adA-Za-z]{1,2}):([\w.-]+)(?::([A-Za-z][\w.-]*))?(?::([+-]\d+))?>")
KINDS = "m z s q n x v w y M Z Q N X".split()
# archive member, header rows, columns before the first snippet, file number of the first snippet
SOURCE = {("Buse", "java"): ("DatasetBW.zip", "oracle.csv", 0, 2, 1), ("Scalabrino", "java"): ("Dataset.zip", "Dataset/scores.csv", 1, 1, 1),
          ("Dorn", "java"): ("DatasetDorn.zip", "dataset/scores/java.csv", 0, 1, 101), ("Dorn", "python"): ("DatasetDorn.zip", "dataset/scores/python.csv", 0, 1, 0),
          ("Dorn", "cuda"): ("DatasetDorn.zip", "dataset/scores/cuda.csv", 0, 1, 0)}


def number(cell):
    try: v = float(cell)
    except ValueError: return None
    return v if math.isfinite(v) else None


def matrix(folder, key):
    """file number -> list of ratings (one per reader who rated the snippet)"""
    name, member, head, before, first = SOURCE[key]
    with zipfile.ZipFile(Path(folder) / name) as z: rows = list(csv.reader(io.StringIO(z.read(member).decode("utf-8", "replace"))))[head:]
    width = max(map(len, rows)); return {first + k - before: [v for r in rows if len(r) > k for v in [number(r[k])] if v is not None] for k in range(before - 1, width)}


def standardise(means, pool=None):
    x = list((pool or means).values()); mu = math.fsum(x) / len(x); sd = math.sqrt(math.fsum((v - mu) * (v - mu) for v in x) / len(x)); return {k: (v - mu) / sd for k, v in means.items()}


def single(v): return struct.unpack("<f", struct.pack("<f", v))[0]


def unit(means): lo, hi = min(means.values()), max(means.values()); return {k: (v - lo) / (hi - lo) for k, v in means.items()}


def build(folder, locator):
    """snippet -> {kind: value}.  Snippets outside the study table are named Benchmark-language-number and have no scores."""
    with open(locator, newline="", encoding="utf-8") as f: study = {(r["dataset_name"], r["language"], int(r["original_snippet_id"])): r["rq0_id"] for r in csv.DictReader(f)}
    R = {}; pool, group, old, dorn = {}, {}, {}, {}
    for key in SOURCE:
        M = matrix(folder, key)
        for k, v in sorted(M.items()):
            if k < SOURCE[key][4] or not v: continue
            ident = study.get((*key, k), f"{key[0]}-{key[1]}-{k}"); mean = math.fsum(v) / len(v); sq = math.fsum((x - mean) * (x - mean) for x in v)
            r = R[ident] = dict(m=mean, n=min(v), x=max(v), w=math.sqrt(sq / len(v)), M=mean, N=min(v), X=max(v))
            if len(v) > 1: r["v"] = math.sqrt(sq / (len(v) - 1))
            if key == ("Dorn", "java"):  # the first mapping stored single-precision values; file 101 matches no rating column
                r["M"], r["N"], r["X"] = (single(11 / 3), 2.0, 5.0) if k == 101 else (single(math.fsum(M[k - 1]) / len(M[k - 1])), min(M[k - 1]), max(M[k - 1]))
            if key[0] == "Dorn": dorn[ident] = mean
            if (*key, k) in study and not ident.startswith("jnew_"):  # the 552 snippets of the main experiments define the pools
                name = "Dorn-python-cuda" if key[1] != "java" else "-".join(key); pool.setdefault(name, {})[ident] = mean; group.setdefault(key, {})[ident] = mean; old.setdefault(name, {})[ident] = r["M"]
    for i, v in standardise(dorn).items(): R[i]["y"] = v
    for table, kind, f in ((pool, "z", standardise), (group, "s", standardise), (pool, "q", unit), (old, "Z", standardise), (old, "Q", unit)):
        for name, d in table.items():
            for i, v in (f(d, dorn) if kind in "zZ" and name == "Dorn-python-cuda" else f(d)).items(): R[i][kind] = v
    return R


def load(path):
    with open(path, newline="") as f: return {r["snippet"]: {k: float(r[c]) for k, c in ((k, COLUMN[k]) for k in KINDS) if r[c]} for r in csv.DictReader(f)}


COLUMN = dict(m="mean_rating", z="z_within_pool", s="z_within_benchmark_and_language", q="scaled_0_1_within_pool", n="min_rating", x="max_rating", v="sd_rating", w="sd_rating_n", y="z_within_dorn", M="mean_rating_misaligned", Z="z_within_pool_misaligned", Q="scaled_0_1_misaligned", N="min_rating_misaligned", X="max_rating_misaligned")


def order(v):  # position of a double in the ordered list of all doubles
    n = struct.unpack("<q", struct.pack("<d", v))[0]; return n if n >= 0 else -(n & 0x7FFFFFFFFFFFFFFF)


def double(n): return struct.unpack("<d", struct.pack("<q", n if n >= 0 else (-n) | -0x8000000000000000))[0]


def value(R, kind, a, b=None):
    if b is None: return abs(R[a]["z"] - R[a]["Z"]) if kind == "c" else R[a][kind]
    d = R[a][kind[1]] - R[b][kind[1]]; return abs(d) if kind[0] == "a" else d


def decode(text, R):
    def one(m): v = value(R, *m.group(1, 2, 3)); k = m.group(4); return repr(double(order(v) + int(k)) if k else v)
    return TOKEN.sub(one, re.sub(r'"(<r:[^">]+>)"', r"\1", text))


def restore_one(a):
    root, e, ratings = a; p = Path(root) / e["path"]; b = p.read_bytes(); h = hashlib.sha256(b).hexdigest()
    if h == e["shipped_sha256"]:
        new = decode(b.decode("utf-8"), load(ratings)).encode("utf-8")
        if hashlib.sha256(new).hexdigest() != e["restored_sha256"]: return f"{e['path']}: the restored file does not match its recorded SHA-256"
        t = p.with_name(p.name + ".restoring"); t.write_bytes(new); t.replace(p); return "restored"
    return "already restored" if h == e["restored_sha256"] or TOKEN.search(b.decode("utf-8", "replace")) is None else f"{e['path']}: differs from the shipped and from the restored file"


def main():
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "build":
        R = build(a[1], a[2])
        with open(a[3], "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(["snippet", *(COLUMN[k] for k in KINDS)]); w.writerows([i, *(repr(r[k]) if k in r else "" for k in KINDS)] for i, r in R.items())
        print(f"ratings of {len(R)} snippets, {sum('z' in r for r in R.values())} of them in the study"); print("RATINGS_BUILT"); return 0
    if len(a) not in (2, 3) or a[0] not in ("restore", "check"): print(__doc__); return 2
    with open(Path(a[1]) / MANIFEST, newline="") as f: E = list(csv.DictReader(f))
    if a[0] == "check":
        n = sum(TOKEN.search((Path(a[1]) / e["path"]).read_text("utf-8", "replace")) is None for e in E if (Path(a[1]) / e["path"]).exists()); print(f"{len(E)} files with ratings: {n} restored, {len(E) - n} not restored or still packed"); return 0
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(restore_one, [(a[1], e, a[2]) for e in E]))
    bad = [r for r in res if r not in ("restored", "already restored")]; print(f"restored {res.count('restored')}, already restored {res.count('already restored')}, total {len(E)}")
    if bad: print("\n".join(bad)); return 1
    print("RATINGS_OK"); return 0


if __name__ == "__main__": sys.exit(main())
