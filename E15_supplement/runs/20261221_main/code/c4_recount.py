"""Independent recount for C4 (strict parser). Does not import the E14 helper library or c4_row_gain.py: own JSON
reader over the queue file names (as the 20261221_reduction reduce.py), strict verdict re-parsed from raw_output
(stripped output equals `FINAL_VERDICT: A` or `FINAL_VERDICT: B`), plain dictionaries for the counts."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT + "")
R = EXP / "E15_supplement/runs/20261221_main"
OUT = R / "analysis/C4_row_gain"
G = EXP / "E7_rq2_fullgrid_gemma4/runs"
RAW = {"Qwen2.5-VL-7B": ("qwen", G / "20261217_other_models/raw_qwen"),
       "Gemma4-12B": ("gemma4", G / "20261217_other_models/raw_gemma4"),
       "Gemma-3-12B": ("gemma", G / "20261217_other_models/raw_gemma"),
       "Qwen3-VL-8B": ("qwen3", G / "20261219_qwen3_24gb/raw"),
       "InternVL3.5-8B": ("internvl3_5", G / "20261217_other_models/raw_internvl3_5")}
C80, C60 = "monokai_dark__fs20__wrap80__lnon", "monokai_dark__fs20__wrap60__lnon"
queue = [x.strip() for x in open(G / "20261217_main/calls/queue.txt") if x.strip()]
files = {c: [q for q in queue if q.endswith(c + ".jsonl")] for c in (C80, C60)}
assert all(len(v) == 1 for v in files.values()), files
cont = {}
for r in csv.DictReader(open(EXP / "original_archive/data/render_metadata/grid_render_metadata.csv")):
    if r["condition"] in (C80, C60):
        cont[(r["rq0_id"], r["condition"])] = int(r["continuation_rows"])
labels = {r["protocol_pair_id"] for r in csv.DictReader(open(EXP / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv"))}
assert len(labels) == 2938
ref = pd.read_csv(EXP / "E14_cpu_reanalyses/runs/20261220_main/analysis/A10/wrap_reversal_direction.csv")
main = pd.read_csv(OUT / "c4_reversal_by_row_gain.csv")
rows, ok = [], True
for name, (key, d) in RAW.items():
    ver = {}
    stored_mismatch = 0
    for c in (C80, C60):
        for line in open(d / f"{key}__{files[c][0]}"):
            r = json.loads(line)
            if r["pair_id"] not in labels:
                continue
            t = r["raw_output"].strip()
            v = t[-1] if t in ("FINAL_VERDICT: A", "FINAL_VERDICT: B") else None
            stored_mismatch += v != r["strict_choice"]
            pick = r["snippet_first"] if v == "A" else r["snippet_second"] if v == "B" else None
            ver[(c, r["pair_id"], r["order"])] = (pick, r["snippet_first"], r["snippet_second"])
    assert len(ver) == 4 * 2938, (name, len(ver))
    cnt = Counter()
    dirc = Counter()
    for p in sorted(labels):
        a1, a2 = ver[(C80, p, "AB")], ver[(C80, p, "BA")]
        b1, b2 = ver[(C60, p, "AB")], ver[(C60, p, "BA")]
        s_i, s_j = a1[1], a1[2]
        acc80 = a1[0] is not None and a1[0] == a2[0]
        acc60 = b1[0] is not None and b1[0] == b2[0]
        add = {s: cont[(s, C60)] - cont[(s, C80)] for s in (s_i, s_j)}
        if acc80 and acc60 and add[s_i] != add[s_j]:
            fewer = s_i if add[s_i] < add[s_j] else s_j
            k = "rev" if a1[0] != b1[0] else "stable"
            dirc[k] += 1
            dirc[k + "_fewer"] += b1[0] == fewer
        if not acc80:
            continue
        w = a1[0]; o = s_j if w == s_i else s_i
        g = add[w] - add[o]
        b = "negative" if g < 0 else "0" if g == 0 else "1-2" if g <= 2 else "3+"
        cnt[(b, "acc80")] += 1
        if not acc60:
            cnt[(b, "def60")] += 1
        else:
            cnt[(b, "both")] += 1
            cnt[(b, "rev")] += b1[0] != w
    k = ref[(ref.model == name) & (ref.parser == "strict") & (ref.contrast_set == "wrap_anchored") & (ref.population == "all_pairs")].iloc[0]
    vm = (dirc["rev"] == k.reversed_with_unequal_added_rows and dirc["rev_fewer"] == k.reversed_toward_fewer_added
          and dirc["stable"] == k.stable_with_unequal_added_rows and dirc["stable_fewer"] == k.stable_choice_is_fewer)
    ok &= bool(vm)
    print(f"{name}: toward fewer {dirc['rev_fewer']}/{dirc['rev']} vs stable {dirc['stable_fewer']}/{dirc['stable']} "
          f"ref-match={vm}; strict re-parse vs stored field mismatches={stored_mismatch}")
    ok &= stored_mismatch == 0
    for b in ("negative", "0", "1-2", "3+"):
        t = main[(main.model == name) & (main.parser == "strict") & (main.scope == "pooled_pairs") & (main.gain_bin == b)].iloc[0]
        same = (cnt[(b, "acc80")] == t.n_accepted_80 and cnt[(b, "def60")] == t.n_deferred_60
                and cnt[(b, "both")] == t.n_accepted_both and cnt[(b, "rev")] == t.n_reversed)
        ok &= bool(same)
        rows.append(dict(model=name, gain_bin=b, n_accepted_80=cnt[(b, "acc80")], n_deferred_60=cnt[(b, "def60")],
                         n_accepted_both=cnt[(b, "both")], n_reversed=cnt[(b, "rev")],
                         reversal_pct=100 * cnt[(b, "rev")] / cnt[(b, "both")] if cnt[(b, "both")] else float("nan"),
                         deferral_pct=100 * cnt[(b, "def60")] / cnt[(b, "acc80")] if cnt[(b, "acc80")] else float("nan"),
                         matches_main_table=bool(same), ref_direction_counts_match=bool(vm),
                         strict_reparse_mismatches=stored_mismatch))
        print("   ", rows[-1])
pd.DataFrame(rows).to_csv(OUT / "c4_recount_strict.csv", index=False)
print("C4_RECOUNT_DONE all_match=%s" % ok)
