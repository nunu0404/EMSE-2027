"""Independent recount of R2 and R4 (plain Python, no shared code with reduce.py). Prints E14R_CHECK_OK or exits 1."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import json
import sys
from pathlib import Path

ROOT = Path(_REPRO_ROOT + "")
RUN = Path(__file__).resolve().parents[1]
E7 = ROOT / "E7_rq2_fullgrid_gemma4/runs"
SRC = {"Qwen2.5-VL-7B": ("qwen", E7 / "20261217_other_models/raw_qwen"),
       "Gemma4-12B": ("gemma4", E7 / "20261217_other_models/raw_gemma4"),
       "InternVL3.5-8B": ("internvl3_5", E7 / "20261217_other_models/raw_internvl3_5"),
       "Gemma-3-12B": ("gemma", E7 / "20261217_other_models/raw_gemma"),
       "Qwen3-VL-8B": ("qwen3", E7 / "20261219_qwen3_24gb/raw")}
SET = {"Friendly": "friendly_light__fs20__wrap80__lnon", "Monochrome": "mono_light__fs20__wrap80__lnon",
       "Larger type": "monokai_dark__fs24__wrap80__lnon", "60 columns": "monokai_dark__fs20__wrap60__lnon",
       "No indentation": "no_indent", "No blank lines": "no_blank_lines", "Strong blur": "gaussian_sigma_4"}
BASE = "monokai_dark__fs20__wrap80__lnon"
gold = {r["protocol_pair_id"]: r["human_preference"]
        for r in csv.DictReader(open(ROOT / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv"))}
bad = 0
r2 = {(r["parser"], r["model"], r["setting"]): r for r in csv.DictReader(open(RUN / "analysis/R2_joint_reversals/R2_joint_reversals.csv"))}
r4 = {(r["parser"], r["model"]): r for r in csv.DictReader(open(RUN / "analysis/R4_referral_policy/R4_referral_policy.csv"))}
for name, (key, d) in SRC.items():
    sel = {}
    for f in d.glob(f"{key}__c[0-9][0-9]__*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            if r["condition"] not in set(SET.values()) | {BASE} or r["pair_id"] not in gold:
                continue
            for p in ("lenient", "strict"):
                c = r[f"{p}_choice"]
                s = r["snippet_first"] if c == "A" else r["snippet_second"] if c == "B" else None
                sel[(p, r["condition"], r["pair_id"], r["order"])] = s
    for p in ("lenient", "strict"):
        def dec(cond, pid):
            a, b = sel[(p, cond, pid, "AB")], sel[(p, cond, pid, "BA")]
            return a if a is not None and a == b else None
        for lab, cond in SET.items():
            both = rev = 0
            for pid in gold:
                x, y = dec(BASE, pid), dec(cond, pid)
                if x and y:
                    both += 1; rev += x != y
            row = r2[(p, name, lab)]
            if int(row["decided_both"]) != both or int(row["reversed"]) != rev:
                print("R2 MISMATCH", p, name, lab, both, rev, row); bad += 1
        ref80 = ref2 = dis80 = dis2 = 0
        for pid, g in gold.items():
            x, y = dec(BASE, pid), dec(SET["60 columns"], pid)
            if x is None:
                ref80 += 1
            elif x != g:
                dis80 += 1
            if x is None or y is None or x != y:
                ref2 += 1
            elif x != g:
                dis2 += 1
        row = r4[(p, name)]
        got = (int(row["referred_80"]), int(row["referred_two_width"]), int(row["auto_disagree_80"]), int(row["auto_disagree_two_width"]))
        if got != (ref80, ref2, dis80, dis2):
            print("R4 MISMATCH", p, name, got, (ref80, ref2, dis80, dis2)); bad += 1
print("E14R_CHECK_OK" if bad == 0 else f"E14R_CHECK_FAIL {bad}")
sys.exit(1 if bad else 0)
