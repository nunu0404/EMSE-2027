#!/usr/bin/env python3
"""E14 A11 -- E13 completion: reversals among accepted decisions. Exploratory / post hoc. CPU only, no model or API call.
Writes analysis/A11/ (marker E14_A11_OK in analysis/A11/validation.log).

Reversal for a contrast (reference -> target condition): the pair is accepted in both (both orders give a verdict and
choose the same snippet) and the chosen snippet differs; rate = reversals / jointly accepted pairs. Design: the 883
E13 pairs (labels_dorn_corrected/E2_scoring_ONLY.csv). Loaders, parsers and bootstrap are those of the frozen E13
analysis (code/e13_analyze.py, imported read-only): lenient parser primary (E13 Amendment 1), strict alongside;
snippet-cluster pair weights, seed 20261216, 10,000 replicates, one weight matrix per language, equal-weight language
mean; pooled counts shown alongside.
  API judges: base -> wrap60, base -> blur4, base -> repeat (the repeated request = noise reference).
  Open judges (five-judge grid, complete): grid base -> grid wrap60 / blur4; the E13 'repeat' of open judges is
  E2 base vs grid base (identical requests in two runs). That repeat is 0 for judges whose two runs used the same
  device type; it is replaced as the noise reference by the cross-hardware floor where one exists: Qwen3-VL-8B (E2 run on a 48 GB slice vs
  grid on 24 GB slices = the E13 repeat) and Gemma4-12B (grid 48 GB vs the 24 GB run 20261217_main of the same
  calls, base / wrap60 / blur4). For Qwen2.5-VL-7B, Gemma-3-12B and InternVL3.5-8B no cross-hardware rerun exists
  (cell left empty). Excess reversal = target - floor (bootstrap p; Holm over the two targets within judge x parser)."""
import sys
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a05_a12_lib as L  # noqa: E402
E13 = L.EXP / "E13_frontier_api/runs/20261219_api3"
sys.path.insert(0, str(E13 / "code"))
import e13_analyze as E  # noqa: E402

S = L.S
OUT = L.ANA / "A11"
OUT.mkdir(parents=True, exist_ok=True)
log = L.Log(OUT / "validation.log")
L.env_ok()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)

design = E.load_design()
W = E.weights(design, S.B)
OPEN = ["qwen", "gemma4", "gemma", "qwen3", "internvl3_5"]


def rev_parts(ca, cb):
    """per pair: jointly accepted, reversed (chosen arrays (n, 2) of snippets / None)."""
    acc = lambda c: np.array([a is not None and b is not None and a == b for a, b in c])  # noqa: E731
    both = acc(ca) & acc(cb)
    rev = both & (ca[:, 0] != cb[:, 0])
    return rev.astype(float), both.astype(float)


def flip_parts(ca, cb):
    return E.flip_parts(ca, cb)


rows, store = [], {}


def add(model, kind, parser, contrast, tables, ref, tgt):
    for meas, fn in (("reversal_among_jointly_accepted", rev_parts), ("fixed_order_flip", flip_parts)):
        pts, bts, nn, dd = [], [], 0, 0
        per = {}
        for lang in L.LANGS:
            dl = design[design.language == lang]
            ca, cb = E.chosen(tables[ref], dl), E.chosen(tables[tgt], dl)
            num, den = fn(ca, cb)
            w = W[lang]
            with np.errstate(invalid="ignore", divide="ignore"):
                pts.append(num.sum() / den.sum()); bts.append((w @ num) / (w @ den))
            nn += int(num.sum()); dd += int(den.sum()); per[lang] = (int(num.sum()), int(den.sum()))
        pt, bt = float(np.mean(pts)), np.mean(bts, axis=0)
        store[(model, parser, contrast, meas)] = (pt, bt)
        lo, hi = S.ci(bt)
        r = dict(model=E.NAMES.get(model, model), key=model, kind=kind, parser=parser, contrast=contrast, measure=meas,
                 count=nn, denominator=dd, pooled_pct=100 * nn / dd if dd else np.nan, mean_pct=100 * pt, lo=100 * lo, hi=100 * hi)
        for lang in L.LANGS:
            r[f"count_{lang}"], r[f"denominator_{lang}"] = per[lang]
        rows.append(r)


for parser in ("lenient", "strict"):
    for m in E.API_MODELS:
        t, _ = E.load_api(E13 / "raw", m, parser)
        for tgt in ("wrap60", "blur4", "repeat"):
            add(m, "api", parser, f"base->{tgt}", t, "base", tgt)
    for m in OPEN:
        t, val = E.load_open(m, parser, design)
        assert val["grid_complete"], m
        for tgt in ("wrap60", "blur4"):
            add(m, "open", parser, f"gridbase->{tgt}", t, "gbase", tgt)
        add(m, "open", parser, "repeat(E2 base vs grid base)", t, "base", "gbase")
    # Gemma4 cross-hardware: grid 48 GB vs 24 GB run of the same frozen calls
    g48, _ = E.load_open("gemma4", parser, design)
    saved = dict(E.GRIDRAW)
    try:
        E.GRIDRAW["gemma4"] = L.RAW_GEMMA4_24GB
        g24, val = E.load_open("gemma4", parser, design)
        assert val["grid_complete"]
    finally:
        E.GRIDRAW.clear(); E.GRIDRAW.update(saved)
    x = {"g48_" + k: v for k, v in g48.items()}; x.update({"g24_" + k: v for k, v in g24.items()})
    for c in ("gbase", "wrap60", "blur4"):
        add("gemma4", "open", parser, f"crosshw 48GB vs 24GB: {c}", x, "g48_" + c, "g24_" + c)
R = pd.DataFrame(rows)

# excess over the noise reference (floor)
FLOOR = {m: "base->repeat" for m in E.API_MODELS}
FLOOR.update({"qwen3": "repeat(E2 base vs grid base)", "gemma4": "crosshw 48GB vs 24GB: gbase"})
X = []
for parser in ("lenient", "strict"):
    for m, fl in FLOOR.items():
        for meas in ("reversal_among_jointly_accepted", "fixed_order_flip"):
            ps, tmp = {}, []
            for tgt in ("wrap60", "blur4"):
                c = f"base->{tgt}" if m in E.API_MODELS else f"gridbase->{tgt}"
                a, b = store[(m, parser, c, meas)], store[(m, parser, fl, meas)]
                bt = a[1] - b[1]; ps[tgt] = S.boot_p(bt)
                tmp.append(dict(model=E.NAMES.get(m, m), parser=parser, measure=meas, target=c, floor=fl,
                                excess_pp=100 * (a[0] - b[0]), lo=100 * S.ci(bt)[0], hi=100 * S.ci(bt)[1], bootstrap_p=ps[tgt]))
            h = S.holm(ps)
            for r, tgt in zip(tmp, ("wrap60", "blur4")):
                r["holm_p"] = h[tgt]
            X.extend(tmp)
X = pd.DataFrame(X)

# raw-output identity 48 vs 24 GB (Gemma4): all calls, and the E13 design subset of base / wrap60 / blur4
def raw_outputs(d):
    out = {}
    for f in sorted(d.glob("gemma4__c*__*.jsonl")):
        for line in open(f, "rb"):
            r = orjson.loads(line); out[r["call_id"]] = (r["raw_output"], r["condition"], r["snippet_first"], r["snippet_second"])
    return out
a, b = raw_outputs(L.RAW["gemma4"]), raw_outputs(L.RAW_GEMMA4_24GB)
assert set(a) == set(b) and len(a) == 102000
same = sum(a[k][0] == b[k][0] for k in a)
pres = set(zip(design.X, design.Y)) | set(zip(design.Y, design.X))
sub = [k for k in a if a[k][1] in (L.BASE, "gaussian_sigma_4", "monokai_dark__fs20__wrap60__lnon") and (a[k][2], a[k][3]) in pres]
same_sub = sum(a[k][0] == b[k][0] for k in sub)
hw = pd.DataFrame([dict(scope="all 102,000 grid calls", calls=len(a), identical_raw_output=same, differ_pct=100 * (1 - same / len(a))),
                   dict(scope="E13 design presentations, base/wrap60/blur4", calls=len(sub), identical_raw_output=same_sub,
                        differ_pct=100 * (1 - same_sub / len(sub)))])
R.to_csv(OUT / "reversals_and_flips.csv", index=False)
X.to_csv(OUT / "excess_over_floor.csv", index=False)
hw.to_csv(OUT / "gemma4_crosshardware_raw_identity.csv", index=False)

# compact table (lenient primary)
def cell(m, parser, c, meas="reversal_among_jointly_accepted"):
    q = R[(R.key == m) & (R.parser == parser) & (R.contrast == c) & (R.measure == meas)]
    if q.empty:
        return ""
    r = q.iloc[0]
    return f"{r['count']}/{r.denominator} ({r.mean_pct:.1f} [{r.lo:.1f}, {r.hi:.1f}])"
T = []
for parser in ("lenient", "strict"):
    for m in E.API_MODELS + OPEN:
        api = m in E.API_MODELS
        floor = FLOOR.get(m)
        T.append(dict(parser=parser, model=E.NAMES.get(m, m),
                      wrap60=cell(m, parser, "base->wrap60" if api else "gridbase->wrap60"),
                      blur4=cell(m, parser, "base->blur4" if api else "gridbase->blur4"),
                      repeat_or_floor=cell(m, parser, floor) if floor else "not measured (no cross-hardware rerun)",
                      floor_source=floor or "", same_hardware_repeat=("" if api else cell(m, parser, "repeat(E2 base vs grid base)")),
                      floor_flip=(cell(m, parser, floor, "fixed_order_flip") if floor else "")))
T = pd.DataFrame(T); T.to_csv(OUT / "table_reversals.csv", index=False)
log(f"design pairs {len(design)}; bootstrap reps {S.B}, seed {S.SEED}")
log("== reversals among jointly accepted pairs: count/denominator (equal-weight language mean % [95% CI]) ==")
log(T.to_string(index=False))
log("\n== excess over the noise floor (pp) ==")
log(X.round(4).to_string(index=False))
log("\n== Gemma4 48 GB vs 24 GB raw outputs ==")
log(hw.to_string(index=False))
# check: flip rates for the E13 contrasts reproduce E13 analysis/estimates.csv
est = pd.read_csv(E13 / "analysis/estimates.csv")
mx, n = 0.0, 0
for parser in ("lenient", "strict"):
    for m in E.API_MODELS + OPEN:
        api = m in E.API_MODELS
        for tgt, ref_name in (("wrap60", "flip_wrap60"), ("blur4", "flip_blur4"), ("repeat", "flip_repeat")):
            c = (f"base->{tgt}" if api else (f"gridbase->{tgt}" if tgt != "repeat" else "repeat(E2 base vs grid base)"))
            mine = store[(m, parser, c, "fixed_order_flip")][0] * 100
            e = est[(est.model == m) & (est.parser == parser) & (est.language == "equal_weight_mean") & (est.estimand == ref_name)]
            mx = max(mx, abs(float(e.estimate.iloc[0]) - mine)); n += 1
log(f"\ncheck: fixed-order flip rates vs E13 analysis/estimates.csv: {n} values, max abs deviation {mx:.2e}")
assert mx < 1e-9
log.write("E14_A11_OK")
