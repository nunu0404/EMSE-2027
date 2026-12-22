#!/usr/bin/env python3
"""dornfix identity test (new file): the copied pipeline run on labels_dorn_corrected/original must reproduce the
existing E8 outputs. Every CSV cell of analysis/ is compared with analysis_dornfix_original/ (numbers: |diff| <= 1e-12,
text: equal); validation.log and report/independent_check.log are compared as text. Writes
analysis_dornfix_original/identity_test.txt and prints IDENTITY_OK."""
import math
import re
from pathlib import Path
import pandas as pd
RUN = Path(__file__).resolve().parents[2]
A, B = RUN / "analysis", RUN / "analysis_dornfix_original"
lines, n_num, n_txt, worst, bad = [], 0, 0, 0.0, []
for fa in sorted(A.glob("*.csv")):
    fb = B / fa.name
    da, db = pd.read_csv(fa, keep_default_na=False, dtype=str), pd.read_csv(fb, keep_default_na=False, dtype=str)
    if list(da.columns) != list(db.columns) or da.shape != db.shape:
        bad.append(f"{fa.name}: shape/columns differ {da.shape} vs {db.shape}"); continue
    fn, ft, fw = 0, 0, 0.0
    for col in da.columns:
        for x, y in zip(da[col], db[col]):
            try:
                fx, fy = float(x), float(y)
                is_num = x != "" and y != ""
            except ValueError:
                is_num = False
            if is_num and not (x.lower() in ("true", "false")):
                fn += 1
                if math.isnan(fx) or math.isnan(fy):
                    ok = math.isnan(fx) and math.isnan(fy); dev = 0.0 if ok else math.inf
                else:
                    dev = abs(fx - fy); ok = dev <= 1e-12
                fw = max(fw, dev)
                if not ok: bad.append(f"{fa.name}:{col}: {x} vs {y}")
            else:
                ft += 1
                if x != y: bad.append(f"{fa.name}:{col}: '{x}' vs '{y}'")
    n_num += fn; n_txt += ft; worst = max(worst, fw)
    lines.append(f"{fa.name}: rows={len(da)} numeric={fn} text={ft} max_abs_dev={fw:.3e}")
for a, b in ((A / "validation.log", B / "validation.log"),
             (RUN / "report/independent_check.log", RUN / "report_dornfix_original/independent_check.log")):
    same = a.read_text() == b.read_text()
    lines.append(f"{a.relative_to(RUN)} vs {b.relative_to(RUN)}: text identical = {same}")
    if not same and a.name == "independent_check.log":
        # The last number of a line is a floating-point residue (0 or about 1e-14) that depends on the BLAS library
        # behind numpy (MKL or OpenBLAS). It may differ by up to 1e-12; everything else must be equal.
        cut = lambda t: [re.split(r"(?:dev=|max deviation \(pp\): )(?=\S+$)", l) for l in t.splitlines()]
        x, y = cut(a.read_text()), cut(b.read_text())
        same = len(x) == len(y) and all(len(p) == len(q) and p[0] == q[0] and
                                        (len(p) == 1 or abs(float(p[1]) - float(q[1])) <= 1e-12) for p, q in zip(x, y))
        lines.append(f"{a.relative_to(RUN)}: equal apart from floating-point residues up to 1e-12 = {same}")
    if not same: bad.append(f"{a.name} differs")
lines.append(f"TOTAL numeric values compared = {n_num}, text cells compared = {n_txt}, max |deviation| = {worst:.3e}, mismatches = {len(bad)}")
lines += bad[:50]
(B / "identity_test.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
assert not bad
print("IDENTITY_OK")
