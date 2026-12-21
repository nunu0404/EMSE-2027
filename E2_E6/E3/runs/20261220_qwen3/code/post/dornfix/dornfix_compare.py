#!/usr/bin/env python3
"""dornfix identity test: every CSV / TeX / JSON value of <folder>_dornfix_original/ against the existing <folder>/.
Numbers must agree within 1e-12 (NaN = NaN), every other cell exactly.  Logs (.log/.txt) are compared as text and
only reported.  usage: dornfix_compare.py [folder ...]   (default: the four label-dependent output folders)"""
import csv, json, math, re, sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[3]
TOL = 1e-12
NUM = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
csv.field_size_limit(10**9)


def as_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def cmp_cell(a, b, st):
    st["values"] += 1
    fa, fb = as_float(a), as_float(b)
    if fa is not None and fb is not None:
        if math.isnan(fa) and math.isnan(fb):
            return True
        d = abs(fa - fb)
        st["max_dev"] = max(st["max_dev"], d)
        return d <= TOL
    return a == b


def cmp_csv(p, q, st):
    A = list(csv.reader(open(p, newline="", encoding="utf-8")))
    B = list(csv.reader(open(q, newline="", encoding="utf-8")))
    bad = []
    if len(A) != len(B):
        return [f"rows {len(A)} != {len(B)}"]
    for i, (ra, rb) in enumerate(zip(A, B)):
        if len(ra) != len(rb):
            bad.append(f"row {i}: {len(ra)} != {len(rb)} cells"); continue
        for j, (a, b) in enumerate(zip(ra, rb)):
            if not cmp_cell(a, b, st):
                bad.append(f"row {i} col {A[0][j] if j < len(A[0]) else j}: {a!r} != {b!r}")
    return bad


def cmp_tex(p, q, st):
    a, b = p.read_text(), q.read_text()
    if NUM.sub("#", a) != NUM.sub("#", b):
        return ["text outside numbers differs"]
    na, nb = NUM.findall(a), NUM.findall(b)
    return [f"number {x} != {y}" for x, y in zip(na, nb) if not cmp_cell(x.replace(",", ""), y.replace(",", ""), st)]


def flat(o, k=""):
    if isinstance(o, dict):
        for kk, v in o.items():
            yield from flat(v, f"{k}/{kk}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{k}[{i}]")
    else:
        yield k, o


def cmp_json(p, q, st):
    A, B = dict(flat(json.loads(p.read_text()))), dict(flat(json.loads(q.read_text())))
    if set(A) != set(B):
        return ["keys differ"]
    return [f"{k}: {A[k]!r} != {B[k]!r}" for k in A if not cmp_cell(str(A[k]), str(B[k]), st)]


def main(folders):
    total = {"values": 0, "max_dev": 0.0}; failed = 0; lines = []
    for f in folders:
        ref, new = RUN / f, RUN / f"{f}_dornfix_original"
        names = sorted({x.name for x in ref.iterdir()} | {x.name for x in new.iterdir()})
        for n in names:
            if n.upper().startswith("DORNFIX_"):   # files added by the re-scoring (note, check log): not compared
                continue
            p, q = ref / n, new / n
            if not p.exists() or not q.exists():
                lines.append(f"FAIL {f}/{n}: missing in {'new' if p.exists() else 'reference'}"); failed += 1; continue
            st = {"values": 0, "max_dev": 0.0}
            same_bytes = p.read_bytes() == q.read_bytes()
            if n.endswith(".csv"):
                bad = cmp_csv(p, q, st)
            elif n.endswith(".tex"):
                bad = cmp_tex(p, q, st)
            elif n.endswith(".json"):
                bad = cmp_json(p, q, st)
            else:   # logs / README text: reported, not part of the value test
                if same_bytes:
                    lines.append(f"text {f}/{n}: byte-identical")
                else:
                    da = set(p.read_text().splitlines()) ^ set(q.read_text().splitlines())
                    lines.append(f"text {f}/{n}: differs in {len(da)} lines: " + " | ".join(sorted(da))[:600])
                continue
            total["values"] += st["values"]; total["max_dev"] = max(total["max_dev"], st["max_dev"])
            if bad:
                failed += 1
                lines.append(f"FAIL {f}/{n}: {len(bad)} cells differ, e.g. {bad[:3]}")
            else:
                lines.append(f"ok   {f}/{n}: {st['values']} values, max |dev| {st['max_dev']:.3g}, "
                             f"{'byte-identical' if same_bytes else 'not byte-identical'}")
    lines.append(f"IDENTITY {'PASS' if failed == 0 else 'FAIL'}: {total['values']} values compared, "
                 f"max |dev| {total['max_dev']:.3g}, files failing {failed}")
    print("\n".join(lines))
    return failed == 0


if __name__ == "__main__":
    fs = sys.argv[1:] or ["analysis", "analysis_recheck", "analysis_plus", "analysis_supplement"]
    sys.exit(0 if main(fs) else 1)
