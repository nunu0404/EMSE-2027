#!/usr/bin/env python3
"""DORNFIX identity test: compare every file of an existing analysis folder with the folder written by the DORNFIX copy
run on the original labels (LABEL_DIR=labels_dorn_corrected/original).
CSV: same columns, same rows in the same order; numeric cells within 1e-12 (NaN at the same places), other cells equal.
Text files (validation.log): line-by-line diff is listed; lines added by the copy must start with "DORNFIX" (or belong
to its label-free check); no original line may be missing or changed.
usage: compare_identity.py <original analysis dir> <identity-run dir> <json out>
Prints IDENTITY_OK or IDENTITY_FAIL."""
import difflib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

orig, new, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TOL = 1e-12
res = {"original_dir": str(orig), "identity_dir": str(new), "files": {}, "extra_files_in_identity_run": sorted(p.name for p in new.iterdir() if not (orig / p.name).exists())}
ok_all, n_vals, worst = True, 0, 0.0
for f in sorted(orig.iterdir()):
    g = new / f.name; r = {}
    if not g.exists():
        res["files"][f.name] = {"ok": False, "why": "missing"}; ok_all = False; continue
    if f.suffix == ".csv":
        a = pd.read_csv(f, low_memory=False); b = pd.read_csv(g, low_memory=False)
        ok = list(a.columns) == list(b.columns) and a.shape == b.shape
        r.update(rows=len(a), cols=len(a.columns), same_columns=list(a.columns) == list(b.columns), same_shape=a.shape == b.shape)
        mx, nv, bad_cols = 0.0, 0, []
        if ok:
            for c in a.columns:
                x, y = a[c], b[c]; nv += len(x)
                if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(x):
                    xv, yv = x.to_numpy(float), y.to_numpy(float)
                    if not (np.isnan(xv) == np.isnan(yv)).all(): bad_cols.append(c); continue
                    d = np.abs(xv - yv)[~np.isnan(xv)]; m = float(d.max()) if d.size else 0.0; mx = max(mx, m)
                    if m > TOL: bad_cols.append(c)
                else:
                    if not (x.astype(str).fillna("<NA>") == y.astype(str).fillna("<NA>")).all(): bad_cols.append(c)
        ok = ok and not bad_cols
        r.update(values_compared=nv, max_abs_deviation=mx, differing_columns=bad_cols, ok=ok)
        n_vals += nv; worst = max(worst, mx)
    else:
        la, lb = f.read_text().splitlines(), g.read_text().splitlines()
        diff = [d for d in difflib.unified_diff(la, lb, lineterm="", n=0) if d[:1] in "+-" and not d.startswith(("+++", "---"))]
        removed = [d for d in diff if d.startswith("-")]; added = [d[1:] for d in diff if d.startswith("+")]
        # the only allowed additions: DORNFIX lines (LABEL_DIR, pair count, label-free check)
        ok = not removed and all(x.startswith("DORNFIX") for x in added)
        r.update(lines_original=len(la), lines_identity=len(lb), removed_or_changed=removed, added=added, ok=ok)
    res["files"][f.name] = r; ok_all = ok_all and r["ok"]
res.update(csv_values_compared=n_vals, max_abs_deviation=worst, ok=ok_all)
out.write_text(json.dumps(res, indent=1) + "\n")
for k, v in res["files"].items():
    print(k, "ok" if v["ok"] else "DIFFERS", {x: v[x] for x in ("values_compared", "max_abs_deviation", "differing_columns", "removed_or_changed", "added") if x in v})
print(f"extra files in identity run: {res['extra_files_in_identity_run']}")
print(f"compared {n_vals} CSV values; max abs deviation {worst:.3g}")
print("IDENTITY_OK" if ok_all else "IDENTITY_FAIL")
