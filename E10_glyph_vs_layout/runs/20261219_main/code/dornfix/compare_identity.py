#!/usr/bin/env python3
"""Identity test for the dornfix copies: every file under ORIG (recursively) must exist under NEW with the same values.
CSV: same columns, rows and text cells; numeric cells equal within 1e-12 (NaN where NaN). Other text files: equal line
by line after replacing ISO timestamps. Files only in NEW are listed, not compared.
usage: compare_identity.py ORIG NEW [ORIG NEW ...]      Prints IDENTITY_OK."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TS = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?")


def main():
    args = [Path(x) for x in sys.argv[1:]]
    assert args and len(args) % 2 == 0
    n_values = n_files = 0; worst = 0.0; bad = []
    for orig, new in zip(args[::2], args[1::2]):
        for f in sorted(p for p in orig.rglob("*") if p.is_file()):
            g = new / f.relative_to(orig); n_files += 1
            if not g.exists():
                bad.append(f"missing {g}"); continue
            if f.suffix == ".csv":
                a = pd.read_csv(f, keep_default_na=False, dtype=str); b = pd.read_csv(g, keep_default_na=False, dtype=str)
                if list(a.columns) != list(b.columns) or a.shape != b.shape:
                    bad.append(f"shape/columns differ {f}"); continue
                for c in a.columns:
                    x, y = a[c].to_numpy(), b[c].to_numpy()
                    xn, yn = pd.to_numeric(a[c], errors="coerce").to_numpy(), pd.to_numeric(b[c], errors="coerce").to_numpy()
                    num = ~np.isnan(xn) | ~np.isnan(yn) | np.isin(x, ["nan", "NaN"])
                    txt = ~num
                    if (x[txt] != y[txt]).any():
                        bad.append(f"text differs {f} column {c}"); continue
                    both_nan = np.isnan(xn) & np.isnan(yn)
                    d = np.abs(xn - yn)[num & ~both_nan]
                    if np.isnan(d).any() or (d > 1e-12).any():
                        bad.append(f"value differs {f} column {c} max {np.nanmax(d) if len(d) else 'nan'}")
                    if len(d):
                        worst = max(worst, float(np.nanmax(d)))
                    n_values += int(len(x))
            else:
                la = [TS.sub("<ts>", x) for x in f.read_text().splitlines()]
                lb = [TS.sub("<ts>", x) for x in g.read_text().splitlines()]
                if la != lb:
                    k = next((i for i, (u, v) in enumerate(zip(la, lb)) if u != v), min(len(la), len(lb)))
                    bad.append(f"text file differs {f} at line {k + 1}")
                n_values += len(la)
        extra = sorted(str(p.relative_to(new)) for p in new.rglob("*") if p.is_file() and not (orig / p.relative_to(new)).exists())
        if extra:
            print(f"only in {new}: {extra}")
    print(f"files compared {n_files}; cells/lines compared {n_values}; max abs numeric deviation {worst:.3g}")
    for b in bad:
        print("DIFF", b)
    if bad:
        print("IDENTITY_FAIL"); sys.exit(1)
    print("IDENTITY_OK")


if __name__ == "__main__":
    main()
