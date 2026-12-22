"""Independent recount: own reader, verdict from raw output (exact line), plain counting; compared with e21_outcome_changes.csv."""
import csv, json
from pathlib import Path
R = Path(__file__).resolve().parents[1]; E1 = R.parents[2] / "E1_text_vs_image/results/raw"
ids = {r["protocol_pair_id"] for r in csv.DictReader(open(R.parents[2] / "E15_supplement/runs/20261221_main/inputs/pilot883.csv", encoding="utf-8-sig"))}
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B", "internvl3_5": "InternVL3.5-8B"}
def outcome(rows):
    d = {}
    for r in rows:
        if r["protocol_pair_id"] in ids:
            t = r["raw_output"].strip(); d.setdefault(r["protocol_pair_id"], {})[r["order"]] = r["snippet_first"] if t == "FINAL_VERDICT: A" else r["snippet_second"] if t == "FINAL_VERDICT: B" else None
    assert set(d) == ids and all(set(v) == {"AB", "BA"} for v in d.values())
    return {p: v["AB"] if v["AB"] and v["AB"] == v["BA"] else "-" for p, v in d.items()}
tab = {(r["model"], r["contrast"], r["quantity"]): (int(float(r["n"])), int(r["of"])) for r in csv.DictReader(open(R / "analysis/e21_outcome_changes.csv")) if r["parser"] == "strict" and r["scope"] == "pooled" and r["n"]}
n = bad = 0
for m, nm in NAMES.items():
    if not (R / f"raw/{m}.manifest.json").exists(): continue
    raw = [json.loads(l) for l in open(R / f"raw/{m}.jsonl")]; st = lambda a: outcome(json.loads(l) for o in ("AB", "BA") for l in open(E1 / m / f"{a}_{o}.jsonl"))  # noqa: E731
    o = {"TM": outcome(r for r in raw if r["condition"] == "TM"), "T0": st("text"), "I": st("image")}; o["T0d"] = outcome(r for r in raw if r["condition"] == "T0")
    for c in ("TM vs I", "T0d vs I", "T0 vs I", "T0d vs TM", "T0 vs T0d"):
        x, y = (o[k] for k in c.split(" vs ")); both = [p for p in ids if "-" not in (x[p], y[p])]
        for q, v in (("outcome changed", (sum(x[p] != y[p] for p in ids), 883)), ("reversed among accepted in both", (sum(x[p] != y[p] for p in both), len(both)))):
            n += 1
            if tab[nm, c, q] != v: bad += 1; print("DIFF", nm, c, q, tab[nm, c, q], v)
print("counts compared", n, "different", bad, "E21_RECOUNT_OK" if n and not bad else "E21_RECOUNT_FAIL")
