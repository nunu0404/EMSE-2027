"""Identity test (dornfix): compare results_dornfix_original/ with results/ (every CSV value, TeX, logs,
PNG pixels, PDF bytes except CreationDate). Usage: python compare_identity.py > results_dornfix_original/identity_test.log"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../.."))  # package root
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
E1 = Path(_REPRO_ROOT + "/E1_text_vs_image")
A, B = E1 / "results", E1 / "results_dornfix_original"
files = sorted(p.relative_to(B) for p in B.rglob("*") if p.is_file() and p.name not in ("identity_test.log", "DORNFIX_NOTE.md"))
print("files in identity output:", [str(f) for f in files])
tot_vals, worst, problems = 0, 0.0, []
for f in files:
    a, b = A / f, B / f
    if not a.exists():
        problems.append(f"missing in results/: {f}"); continue
    if f.suffix == ".csv":
        da, db = pd.read_csv(a, keep_default_na=True), pd.read_csv(b, keep_default_na=True)
        if list(da.columns) != list(db.columns) or da.shape != db.shape:
            problems.append(f"{f}: shape/columns {da.shape} vs {db.shape}"); continue
        n_f, w_f = 0, 0.0
        for c in da.columns:
            x, y = da[c], db[c]
            if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                xa, ya = x.to_numpy(float), y.to_numpy(float)
                nan_ok = np.isnan(xa) == np.isnan(ya)
                if not nan_ok.all():
                    problems.append(f"{f}:{c} NaN pattern differs ({(~nan_ok).sum()})")
                m = ~np.isnan(xa) & ~np.isnan(ya)
                d = np.abs(xa[m] - ya[m]); w = float(d.max()) if d.size else 0.0
                w_f = max(w_f, w)
                if w > 1e-12: problems.append(f"{f}:{c} max abs dev {w:.3e}")
            else:
                eq = (x.isna() & y.isna()) | (x.astype(object).astype(str) == y.astype(object).astype(str))
                if not eq.all(): problems.append(f"{f}:{c} {int((~eq).sum())} string cells differ")
            n_f += len(x)
        tot_vals += n_f; worst = max(worst, w_f)
        print(f"{f}: {n_f} values, max abs dev {w_f:.3e}")
    elif f.suffix in (".tex", ".log"):
        ta, tb = a.read_text(), b.read_text()
        print(f"{f}: text identical = {ta == tb}")
        if ta != tb:
            import difflib
            problems.append(f"{f}: text differs\n" + "".join(list(difflib.unified_diff(ta.splitlines(1), tb.splitlines(1)))[:40]))
    elif f.suffix == ".png":
        from PIL import Image
        ia, ib = np.asarray(Image.open(a)), np.asarray(Image.open(b))
        same = ia.shape == ib.shape and (ia == ib).all()
        print(f"{f}: pixels identical = {same}; bytes identical = {a.read_bytes() == b.read_bytes()}")
        if not same: problems.append(f"{f}: pixels differ")
    elif f.suffix == ".pdf":
        ra = re.sub(rb"/CreationDate \([^)]*\)", b"", a.read_bytes()); rb_ = re.sub(rb"/CreationDate \([^)]*\)", b"", b.read_bytes())
        print(f"{f}: bytes identical except CreationDate = {ra == rb_}")
        if ra != rb_: problems.append(f"{f}: pdf differs beyond CreationDate")
    else:
        print(f"{f}: not compared")
print(f"\nCSV values compared: {tot_vals}; max abs deviation: {worst:.3e}")
print("PROBLEMS:" if problems else "IDENTITY_TEST PASS", *problems, sep="\n")
