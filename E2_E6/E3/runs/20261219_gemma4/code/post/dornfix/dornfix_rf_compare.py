#!/usr/bin/env python3
"""dornfix forest refit: gate and corrected-run comparisons (no fitting here).
 gate:      forest/ vs forest_dornfix_original/, forest_plus/ vs forest_plus_dornfix_original/ (refit with the original
            Java target), analysis_supplement/ vs analysis_supplement_dornfix_rf_original/.  Numbers within 1e-12,
            every other cell exactly; wall-clock columns (t_*_s, *_median_s, *_p95_s, *_total_s, fit seconds) excluded.
 corrected: forest_dornfix/ and forest_plus_dornfix/ vs the archived ones: Python and CUDA rows must agree within 1e-12;
            Java changes counted.  analysis_supplement_dornfix_rf/ vs analysis_supplement_dornfix/: the forest-free files
            must be byte-identical.
Prints RF_GATE_PASS / RF_GATE_FAIL and RF_CORRECTED_PASS / RF_CORRECTED_FAIL; writes analysis_supplement_dornfix_rf/dornfix_rf_compare.log."""
import json, math, re
from pathlib import Path
import numpy as np, pandas as pd

RUN = Path(__file__).resolve().parents[3]
TOL = 1e-12
TIME = re.compile(r"^t_.*_s$|_median_s$|_p95_s$|_total_s$")
out, gate_fail, corr_fail = [], [], []


def cmp_frames(a: pd.DataFrame, b: pd.DataFrame, name, fails):
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        fails.append(name); out.append(f"FAIL {name}: shape/columns differ"); return
    cols = [c for c in a.columns if not TIME.search(c)]
    n, mx, nbits, bad = 0, 0.0, 0, []
    for c in cols:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            d = np.where(both_nan, 0.0, np.abs(xv - yv))
            if np.isnan(d).any():
                bad.append(c); continue
            mx = max(mx, float(d.max(initial=0))); nbits += int((d > 0).sum())
            if (d > TOL).any():
                bad.append(c)
        else:
            if not (x.astype(str) == y.astype(str)).all():
                bad.append(c)
        n += len(a)
    excl = [c for c in a.columns if TIME.search(c)]
    if bad:
        fails.append(name)
    out.append(f"{'FAIL' if bad else 'ok  '} {name}: {n} values, max |dev| {mx:.3g}, {nbits} numbers not bit-identical"
               + (f", wall-clock columns excluded {excl}" if excl else "") + (f", differing {bad}" if bad else ""))


def cmp_json(p, q, name, fails):
    def flat(o, k=""):
        if isinstance(o, dict):
            for kk, v in o.items():
                yield from flat(v, f"{k}/{kk}")
        else:
            yield k, o
    A, B = dict(flat(json.loads(p.read_text()))), dict(flat(json.loads(q.read_text())))
    bad = [k for k in A if k not in B or not (A[k] == B[k] or (isinstance(A[k], float) and abs(A[k] - B[k]) <= TOL))]
    if bad or set(A) != set(B):
        fails.append(name)
    out.append(f"{'FAIL' if bad else 'ok  '} {name}: {len(A)} values" + (f", differing {bad}" if bad else ""))


# ------------------------------------------------------------------ gate
for ref, new in (("forest", "forest_dornfix_original"), ("forest_plus", "forest_plus_dornfix_original")):
    for f in ("snippet_predictions.csv", "timing.csv"):
        cmp_frames(pd.read_csv(RUN / ref / f), pd.read_csv(RUN / new / f), f"gate {new}/{f}", gate_fail)
    cmp_json(RUN / ref / "forest_reproduction_check.json", RUN / new / "forest_reproduction_check.json",
             f"gate {new}/forest_reproduction_check.json", gate_fail)
    m = json.loads((RUN / new / "forest_run_meta.json").read_text())
    out.append(f"info {new}/forest_run_meta.json: fit times only (not compared); java target {m.get('dornfix_java_target')}")
ref, new = RUN / "analysis_supplement", RUN / "analysis_supplement_dornfix_rf_original"
for p in sorted(ref.glob("*.csv")):
    cmp_frames(pd.read_csv(p), pd.read_csv(new / p.name), f"gate analysis_supplement_dornfix_rf_original/{p.name}", gate_fail)
a, b = (ref / "validation.log").read_text().splitlines(), (new / "validation.log").read_text().splitlines()
out.append(f"info validation.log lines differing from analysis_supplement: {sorted(set(a) ^ set(b))}")
out.append("RF_GATE_PASS" if not gate_fail else f"RF_GATE_FAIL {gate_fail}")

# ------------------------------------------------------------------ corrected
for ref, new in (("forest", "forest_dornfix"), ("forest_plus", "forest_plus_dornfix")):
    A, B = pd.read_csv(RUN / ref / "snippet_predictions.csv"), pd.read_csv(RUN / new / "snippet_predictions.csv")
    key = ["repeat", "route", "variant", "snippet", "language", "fold", "status"]
    ok_keys = A[key].astype(str).equals(B[key].astype(str))
    d = (A.predicted_score - B.predicted_score).abs()
    pc = A.language.isin(["python", "cuda"])
    pc_max = float(d[pc].fillna(0).max()); j = A.language.eq("java") & A.predicted_score.notna()
    good = ok_keys and pc_max <= TOL and (A.predicted_score.isna() == B.predicted_score.isna()).all()
    if not good:
        corr_fail.append(new)
    out.append(f"{'ok  ' if good else 'FAIL'} {new}/snippet_predictions.csv: same rows {ok_keys}; Python/CUDA rows {int(pc.sum())}, "
               f"max |dev| vs {ref}/ {pc_max:.3g}; Java rows {int(j.sum())}, changed {int((d[j] > TOL).sum())}, "
               f"max |change| {float(d[j].max()):.3f}")
for f in ("logit_accuracy_contrasts.csv", "independent_recount.csv"):
    same = (RUN / "analysis_supplement_dornfix" / f).read_bytes() == (RUN / "analysis_supplement_dornfix_rf" / f).read_bytes()
    if not same:
        corr_fail.append(f)
    out.append(f"{'ok  ' if same else 'FAIL'} analysis_supplement_dornfix_rf/{f} byte-identical to analysis_supplement_dornfix/{f}")
out.append("RF_CORRECTED_PASS" if not corr_fail else f"RF_CORRECTED_FAIL {corr_fail}")
print("\n".join(out))
(RUN / "analysis_supplement_dornfix_rf" / "dornfix_rf_compare.log").write_text("\n".join(out) + "\n")
