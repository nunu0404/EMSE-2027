#!/usr/bin/env python3
"""Independent check of the headline counts of E14 A02 and A13.
Separate code path: reads the raw JSONL files directly (no a02_lib, no source-experiment analysis code, no
paired.csv / pair_level tables except E12, whose held-out winners are only available joined in pair_outcomes.csv),
recomputes the counts and point estimates and compares them with analysis/A02 and analysis/A13.
Prints E14_CHECK_A02_A13_OK if every comparison holds."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
X = Path(_REPRO_ROOT + "")
RUN = X / "E14_cpu_reanalyses/runs/20261220_main"
A2, A13 = RUN / "analysis/A02", RUN / "analysis/A13"
GR = X / "E7_rq2_fullgrid_gemma4/runs"
NM = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B", "gemma": "Gemma-3-12B",
      "qwen3": "Qwen3-VL-8B"}
BASE = "monokai_dark__fs20__wrap80__lnon"
fails = []


def ok(name, mine, theirs, tol=1e-6):
    good = abs(float(mine) - float(theirs)) <= tol
    print(f"{'OK  ' if good else 'FAIL'} {name}: independent {mine} vs analysis {theirs}")
    if not good:
        fails.append(name)


# ------------------------------------------------------------------ grid (raw JSONL)
rq2 = pd.read_csv(X / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv")
KEEP = set(rq2.protocol_pair_id)


def grid_decisions(path_glob_dir, key, parser):
    """(condition, pair) -> 'D' or chosen snippet; reads every condition file of the run."""
    calls = defaultdict(dict)
    for f in sorted(p for p in Path(path_glob_dir).glob(f"{key}__c*.jsonl") if not p.name.endswith(".errors.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["pair_id"] not in KEEP:
                continue
            ch = r[f"{parser}_choice"]
            calls[(r["condition"], r["pair_id"])][r["order"]] = (r["snippet_first"] if ch == "A" else r["snippet_second"] if ch == "B" else None)
    return {k: (v["AB"] if v["AB"] is not None and v["AB"] == v["BA"] else "D") for k, v in calls.items()}


def archive_g4():
    base = X / "original_archive/results/rq2_reliability"
    calls = defaultdict(dict)
    for f in [base / "reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl",
              base / "reduced_grid_extensions/blur12_extension/raw_calls/gemma4_blur12_raw.jsonl",
              base / "reduced_grid_extensions/friendly_extension/raw_calls/gemma4_friendly_raw.jsonl"]:
        for line in open(f):
            r = json.loads(line)
            if r["pair_id"] in KEEP:
                ch = r["parsed_choice"]
                calls[(r["condition"], r["pair_id"])][r["order"]] = (r["snippet_first"] if ch == "A" else r["snippet_second"] if ch == "B" else None)
    return {k: (v["AB"] if v["AB"] is not None and v["AB"] == v["BA"] else "D") for k, v in calls.items()}


def changed(d1, c1, d2, c2):
    return sum(d1[(c1, p)] != d2[(c2, p)] for p in KEEP)


tier = pd.read_csv(A2 / "tier_table.csv")
ex = pd.read_csv(A2 / "wrap60_changed_excess_over_floors.csv")
W60 = "monokai_dark__fs20__wrap60__lnon"
arch = archive_g4()
ok("archived Gemma4 wrap-60 changed outcomes ('865')", changed(arch, BASE, arch, W60), ex[ex.source == "archived_gemma4_grid"].wrap60_changed.iloc[0], 0)
raw = {m: GR / ("20261219_qwen3_24gb/raw" if m == "qwen3" else f"20261217_other_models/raw_{m}") for m in NM}
for parser in ("strict", "lenient"):
    dec = {m: grid_decisions(raw[m], m, parser) for m in NM}
    for m in NM:
        t = tier[(tier.source == "grid") & (tier.parser == parser) & (tier.model == NM[m])].set_index("group")
        ok(f"{NM[m]} {parser} wrap-60 anchored changed", changed(dec[m], BASE, dec[m], W60), t.loc["wrap_width_anchored", "changed_outcome_count"], 0)
        ok(f"{NM[m]} {parser} sigma=1 changed", changed(dec[m], BASE, dec[m], "gaussian_sigma_1"), t.loc["gaussian_sigma_1", "changed_outcome_count"], 0)
        ok(f"{NM[m]} {parser} sigma=4 changed", changed(dec[m], BASE, dec[m], "gaussian_sigma_4"), t.loc["gaussian_sigma_4", "changed_outcome_count"], 0)
        th = [changed(dec[m], BASE, dec[m], f"{c}__fs20__wrap80__lnon") for c in ("friendly_light", "mono_light")]
        ok(f"{NM[m]} {parser} theme anchored changed (sum of 2)", sum(th), t.loc["theme_anchored", "changed_outcome_count"], 0)
    d24 = grid_decisions(GR / "20261217_main/raw", "gemma4", parser)
    conds = sorted({c for c, _ in d24})
    tot = sum(changed(dec["gemma4"], c, d24, c) for c in conds)
    t = tier[(tier.source == "grid") & (tier.parser == parser) & (tier.model == NM["gemma4"])].set_index("group")
    ok(f"Gemma4 {parser} 48 vs 24 GB changed (sum over {len(conds)} conditions)", tot, t.loc["rerun_48v24GB", "changed_outcome_count"], 0)

# ------------------------------------------------------------------ E1 (raw JSONL + corrected labels)
r1 = pd.read_csv(X / "labels_dorn_corrected/rq1_pairs_9000_seed42.csv").set_index("protocol_pair_id")
E1R = X / "E1_text_vs_image/results/raw"


def e1_calls(m, arm):
    out = {}
    if arm == "archive":
        base = X / f"original_archive/results/rq1_viability/raw_inference/{m}"
        eff = {}
        if (base / "effective_logits.jsonl").exists():
            for line in open(base / "effective_logits.jsonl"):
                r = json.loads(line); eff[(r["pair_id"], r["order"])] = r["effective_margin"]
        for line in open(base / "raw.jsonl"):
            r = json.loads(line)
            k = (r["pair_id"], r["order"])
            out[k] = (r["parsed_choice"], r["snippet_first"], r["snippet_second"], eff[k] if eff else r["margin"])
    else:
        for o in ("AB", "BA"):
            for line in open(E1R / m / f"{arm}_{o}.jsonl"):
                r = json.loads(line)
                out[(r["protocol_pair_id"], r["order"])] = (r["parsed_choice"], r["snippet_first"], r["snippet_second"], r["effective_margin"])
    return out


def e1_pairs(c):
    res = {}
    for pid in r1.index:
        ab, ba = c[(pid, "AB")], c[(pid, "BA")]
        s_ab = ab[1] if ab[0] == "A" else ab[2] if ab[0] == "B" else None
        s_ba = ba[1] if ba[0] == "A" else ba[2] if ba[0] == "B" else None
        outc = s_ab if (s_ab is not None and s_ab == s_ba) else "D"
        mc = None if (ab[3] is None or ba[3] is None) else (ab[3] - ba[3]) / 2   # positive favours the AB-first snippet
        res[pid] = (outc, mc, ab[1])
    return res


rqc = pd.read_csv(A2 / "rq1_churn_vs_floors.csv")
gain = pd.read_csv(A13 / "gain_tie_rules.csv")
pilot = set(rq2.pair_id)
pil_ids = {pid for pid in r1.index if r1.loc[pid, "pair_id"] in pilot}
for m in NM:
    P = {a: e1_pairs(e1_calls(m, a)) for a in ("archive", "text", "image")}
    rr = rqc[(rqc.model == NM[m])].set_index(["scope", "comparison"])
    ok(f"{NM[m]} E1 image (archive) vs text changed, 8,809 pairs", sum(P["archive"][p][0] != P["text"][p][0] for p in r1.index),
       rr.loc[("full", "image_archive vs text"), "changed_per_contrast"], 0)
    ok(f"{NM[m]} E1 archive vs re-run image changed, 8,809 pairs", sum(P["archive"][p][0] != P["image"][p][0] for p in r1.index),
       rr.loc[("full", "FLOOR rerun, other environment: archived image arm vs same-environment image re-run"), "changed_per_contrast"], 0)
    ok(f"{NM[m]} E1 image (archive) vs text changed, 2,938 pairs", sum(P["archive"][p][0] != P["text"][p][0] for p in pil_ids),
       rr.loc[("pilot", "image_archive vs text"), "changed_per_contrast"], 0)
    # A13: gains, equal-weight language mean, both tie rules
    for arm in ("archive", "text", "image"):
        g = gain[(gain.section == "E1") & (gain.scope == "full") & (gain.model == NM[m]) & (gain.arm == arm)
                 & (gain.language == "equal_weight_mean")].iloc[0]
        gh, ge, ties = [], [], 0
        for lang in ("java", "python", "cuda"):
            ids = r1.index[r1.language == lang]
            sh = se = 0.0
            for pid in ids:
                outc, mc, first_ab = P[arm][pid]
                pref = r1.loc[pid, "human_preference"]
                rc = 1.0 if outc == pref else 0.5 if outc == "D" else 0.0
                if mc is None or mc == 0:
                    ties += mc == 0
                    sh += 0.5 - rc; se += 0.0 - rc
                else:
                    ch = first_ab if mc > 0 else (r1.loc[pid, "snippet_j"] if first_ab == r1.loc[pid, "snippet_i"] else r1.loc[pid, "snippet_i"])
                    v = 1.0 if ch == pref else 0.0
                    sh += v - rc; se += v - rc
            gh.append(sh / len(ids)); ge.append(se / len(ids))
        ok(f"{NM[m]} E1 full {arm} gain, undecided 0.5", round(100 * sum(gh) / 3, 6), round(g.gain_half, 6), 1e-5)
        ok(f"{NM[m]} E1 full {arm} gain, undecided as error", round(100 * sum(ge) / 3, 6), round(g.gain_err, 6), 1e-5)
        ok(f"{NM[m]} E1 full {arm} exact ties", ties, g.ties, 0)

# ------------------------------------------------------------------ E12 (from margins and winners only)
for run in ("20261218_main", "20261219_three_models"):
    po = pd.read_csv(X / f"E12_brown_comparisons/runs/{run}/analysis/pair_outcomes.csv")
    for (m, parser), q in po.groupby(["model", "parser"]):
        h = e = rc_ = 0.0
        for r in q.itertuples():
            acc = isinstance(r.v_XY, str) and isinstance(r.v_YX, str) and r.v_XY != r.v_YX
            ch = (r.X if r.v_XY == "A" else r.Y) if acc else None
            rc = 1.0 if ch == r.human_winner else 0.5 if ch is None else 0.0
            if pd.isna(r.margin_XY) or pd.isna(r.margin_YX) or r.margin_XY - r.margin_YX == 0:
                h += 0.5 - rc; e -= rc
            else:
                s = r.X if r.margin_XY - r.margin_YX > 0 else r.Y
                v = float(s == r.human_winner); h += v - rc; e += v - rc
        g = gain[(gain.section == "E12") & (gain.scope == run) & (gain.model == NM.get(m, m)) & (gain.parser == parser)].iloc[0]
        ok(f"E12 {run} {m} {parser} gain 0.5", 100 * h / len(q), g.gain_half, 1e-9)
        ok(f"E12 {run} {m} {parser} gain err", 100 * e / len(q), g.gain_err, 1e-9)

print("E14_CHECK_A02_A13_OK" if not fails else f"E14_CHECK_A02_A13_FAIL {len(fails)}: {fails}")
