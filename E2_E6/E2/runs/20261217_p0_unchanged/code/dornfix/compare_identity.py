#!/usr/bin/env python3
"""Identity test for the Dorn-Java re-scoring copy (new file, not a copy of an original script).

  compare_identity.py <run dir>

Compares, value by value, the existing outputs with the outputs of the copied pipeline run on the byte copies of
the original labels (labels_dorn_corrected/original):
  analysis/ vs analysis_dornfix_original/, analysis_lenient/ vs analysis_lenient_dornfix_original/  (every file),
  report/independent_check.log vs analysis_dornfix_original/independent_check.log.
CSV cells: numeric if both parse as float (|diff| <= 1e-12, NaN == NaN), else exact string match.
Text files: same token by token, numbers compared numerically; validation.log may differ only in the added
'label file ...' line and the output path in the ANALYSIS_OK line.  Writes analysis_dornfix_original/identity_check.log.
"""
import csv, math, re, sys
from pathlib import Path

RUN = Path(sys.argv[1]).resolve()
TOL = 1e-12
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|NaN|inf")
stats = {"values": 0, "numeric": 0, "max_dev": 0.0, "fail": []}


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def same_value(a, b, where):
    stats["values"] += 1
    fa, fb = num(a), num(b)
    if fa is not None and fb is not None:
        stats["numeric"] += 1
        if math.isnan(fa) or math.isnan(fb):
            ok = math.isnan(fa) and math.isnan(fb)
        else:
            d = abs(fa - fb); stats["max_dev"] = max(stats["max_dev"], d); ok = d <= TOL
    else:
        ok = a == b
    if not ok:
        stats["fail"].append(f"{where}: {a!r} != {b!r}")


def cmp_csv(p, q):
    A = list(csv.reader(open(p, newline=""))); B = list(csv.reader(open(q, newline="")))
    if len(A) != len(B) or any(len(x) != len(y) for x, y in zip(A, B)):
        stats["fail"].append(f"{q}: shape {len(A)} vs {len(B)} rows"); return
    for i, (x, y) in enumerate(zip(A, B)):
        for j, (a, b) in enumerate(zip(x, y)):
            same_value(a, b, f"{q.name}[{i},{j}]")


def cmp_text(p, q, ignore=()):
    A = [l for l in open(p).read().splitlines() if not any(l.startswith(s) for s in ignore)]
    B = [l for l in open(q).read().splitlines() if not any(l.startswith(s) for s in ignore)]
    if len(A) != len(B):
        stats["fail"].append(f"{q}: {len(A)} vs {len(B)} lines"); return
    for i, (x, y) in enumerate(zip(A, B)):
        tx, ty = NUM.split(x), NUM.split(y)
        nx, ny = NUM.findall(x), NUM.findall(y)
        if tx != ty or len(nx) != len(ny):
            stats["fail"].append(f"{q.name}:{i + 1}: {x!r} != {y!r}"); continue
        for a, b in zip(nx, ny):
            same_value(a, b, f"{q.name}:{i + 1}")


lines = []
for old, new in (("analysis", "analysis_dornfix_original"), ("analysis_lenient", "analysis_lenient_dornfix_original")):
    o, n = RUN / old, RUN / new
    names_o = sorted(f.name for f in o.iterdir()); names_n = sorted(f.name for f in n.iterdir())
    extra = sorted(set(names_n) - set(names_o) - {"independent_check.log", "identity_check.log", "label_count_check.log"})
    missing = sorted(set(names_o) - set(names_n))
    if extra or missing:
        stats["fail"].append(f"{new}: missing {missing}, extra {extra}")
    for name in names_o:
        if name not in names_n:
            continue
        before = stats["values"]
        if name.endswith(".csv"):
            cmp_csv(o / name, n / name)
        elif name == "validation.log":
            cmp_text(o / name, n / name, ignore=("label file ", "ANALYSIS_OK "))
        else:
            cmp_text(o / name, n / name)
        lines.append(f"{old}/{name} vs {new}/{name}: {stats['values'] - before} values")
before = stats["values"]
cmp_text(RUN / "report/independent_check.log", RUN / "analysis_dornfix_original/independent_check.log")
lines.append(f"report/independent_check.log vs analysis_dornfix_original/independent_check.log: "
             f"{stats['values'] - before} values")
lines.append(f"values compared {stats['values']} (numeric {stats['numeric']}), max numeric deviation "
             f"{stats['max_dev']:.3e}, mismatches {len(stats['fail'])}")
lines += stats["fail"][:50]
lines.append("IDENTITY_OK" if not stats["fail"] else "IDENTITY_FAILED")
print("\n".join(lines))
(RUN / "analysis_dornfix_original/identity_check.log").write_text("\n".join(lines) + "\n")
sys.exit(0 if not stats["fail"] else 1)
