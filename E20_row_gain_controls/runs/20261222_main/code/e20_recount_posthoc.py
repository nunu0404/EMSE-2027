"""Independent recount of e20_posthoc_other_changes.csv: own reader, verdicts re-parsed from raw output, plain counting."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, json
from pathlib import Path
EXP = Path(_REPRO_ROOT); G = EXP / "E7_rq2_fullgrid_gemma4/runs"; R = EXP / "E20_row_gain_controls/runs/20261222_main"
RAW = {"Qwen2.5-VL-7B": ("qwen", G / "20261217_other_models/raw_qwen"), "Gemma4-12B": ("gemma4", G / "20261217_other_models/raw_gemma4"),
       "Gemma-3-12B": ("gemma", G / "20261217_other_models/raw_gemma"), "Qwen3-VL-8B": ("qwen3", G / "20261219_qwen3_24gb/raw"),
       "InternVL3.5-8B": ("internvl3_5", G / "20261217_other_models/raw_internvl3_5")}
C = {"width 60": "c08__monokai_dark__fs20__wrap60__lnon", "Friendly": "c10__friendly_light__fs20__wrap80__lnon", "Mono-light": "c11__mono_light__fs20__wrap80__lnon",
     "24 px": "c09__monokai_dark__fs24__wrap80__lnon", "blur 1": "c14__gaussian_sigma_1", "blur 2": "c15__gaussian_sigma_2", "blur 4": "c16__gaussian_sigma_4"}
B80, B60 = "monokai_dark__fs20__wrap80__lnon", "monokai_dark__fs20__wrap60__lnon"
rows = {(r["rq0_id"], r["condition"]): int(r["continuation_rows"]) for r in csv.DictReader(open(EXP / "original_archive/data/render_metadata/grid_render_metadata.csv"))}
labels = {r["protocol_pair_id"] for r in csv.DictReader(open(EXP / "labels_dorn_corrected/rq2_pairs_3000_seed42.csv"))}
tab = {(r["model"], r["change"]): (r["reversed_all"], r["reversed_3plus"], r["reversed_negative"]) for r in csv.DictReader(open(R / "analysis/e20_posthoc_other_changes.csv"))}
def chosen(path):
    d, pair = {}, {}
    for line in open(path):
        r = json.loads(line); p = r["pair_id"]
        if p in labels:
            t = r["raw_output"].strip(); d.setdefault(p, []).append(r["snippet_first"] if t == "FINAL_VERDICT: A" else r["snippet_second"] if t == "FINAL_VERDICT: B" else None)
            pair[p] = (r["snippet_first"], r["snippet_second"])
    assert len(d) == 2938 and all(len(v) == 2 for v in d.values())
    return {p: v[0] for p, v in d.items() if v[0] and v[0] == v[1]}, pair
n = bad = 0
for name, (key, folder) in RAW.items():
    base, pair = chosen(folder / f"{key}__c07__{B80}.jsonl"); gain = {}
    for p, w in base.items():
        o = [s for s in pair[p] if s != w][0]; gain[p] = (rows[w, B60] - rows[w, B80]) - (rows[o, B60] - rows[o, B80])
    for change, f in C.items():
        now, _ = chosen(folder / f"{key}__{f}.jsonl"); both = [p for p in base if p in now]
        mine = tuple(f"{sum(now[p] != base[p] for p in s)}/{len(s)}" for s in (both, [p for p in both if gain[p] >= 3], [p for p in both if gain[p] < 0]))
        n += 1
        if mine != tab[name, change]: bad += 1; print("DIFF", name, change, mine, tab[name, change])
print("rows compared", n, "different", bad); print("E20_RECOUNT_POSTHOC_OK" if n == 35 and not bad else "E20_RECOUNT_POSTHOC_FAIL")
