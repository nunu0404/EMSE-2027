#!/usr/bin/env python3
"""Independent recomputation of the main E1 numbers straight from the raw JSONL files.
Shares no code with e1_analyze.py: own parser, own pair assembly, plain means (no bootstrap).
dornfix copy (2026-12-19): raw JSONL from results/; pipeline outputs and the log in
results_dornfix_original/ or results_dornfix/ (chosen by LABEL_DIR); the pair count and the human
preference of every pair are checked against $LABEL_DIR/rq1_pairs_9000_seed42.csv; raw calls of
pairs that are not in the label file are skipped."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../.."))  # package root
import json, csv, re, collections, os
from pathlib import Path
RAW = Path(_REPRO_ROOT + "/E1_text_vs_image/results")
LABEL_DIR = Path(os.environ["LABEL_DIR"]).resolve()
_LBL = Path(_REPRO_ROOT + "/labels_dorn_corrected")
R = {_LBL / "original": RAW.parent / "results_dornfix_original", _LBL: RAW.parent / "results_dornfix"}[LABEL_DIR]
label_pref = {r["protocol_pair_id"]: r["human_preference"] for r in csv.DictReader(open(LABEL_DIR / "rq1_pairs_9000_seed42.csv"))}
LANGS = ["java", "python", "cuda"]
pref, lang = {}, {}
with open(R / "paired.csv") as f:           # only the design columns are used (pair -> language, human preference)
    for r in csv.DictReader(f):
        if r["scope"] == "full" and r["model_key"] == "qwen":
            pref[r["protocol_pair_id"]] = r["human_preference"]; lang[r["protocol_pair_id"]] = r["language"]
assert len(pref) == len(label_pref) and pref == label_pref
VALID = re.compile(r"FINAL_VERDICT: ([AB])")
ORIG = re.compile(r"FINAL_VERDICT\s*:\s*([AB])\b", re.I)   # archived parser: last match anywhere in the output
PARSER = "original"
def choice(text):
    if PARSER == "strict":
        m = VALID.fullmatch(text.strip()); return m.group(1) if m else None
    ms = list(ORIG.finditer(text or "")); return ms[-1].group(1).upper() if ms else None
def load(model, stem):
    d = {}
    for o in ("AB", "BA"):
        seen = set()
        for l in open(RAW / f"raw/{model}/{stem}_{o}.jsonl"):
            r = json.loads(l); k = r["protocol_pair_id"]
            assert k not in seen; seen.add(k)
            m = choice(r["raw_output"])
            ch = None if not m else (r["snippet_first"] if m == "A" else r["snippet_second"])
            mg = r.get("effective_margin", r.get("margin"))
            d.setdefault(k, {})[o] = (ch, mg, r["snippet_first"], r["snippet_second"])
        assert len(seen) == 9000          # raw call files are complete (9,000 calls per order)
    return d
def metrics(d):
    per = collections.defaultdict(lambda: collections.Counter())
    for k, v in d.items():
        if k not in pref:
            continue
        c = per[lang[k]]; c["n"] += 1
        (a, ma, f, s), (b, mb, f2, s2) = v["AB"], v["BA"]
        assert (f, s) == (s2, f2)
        if a is not None and b is not None and a == b:
            c["acc"] += 1; c["acc_ok"] += a == pref[k]
        if ma is not None and mb is not None:
            m = (ma - mb) / 2            # > 0 favours the snippet shown first in AB
            if m != 0: c["avg_ok"] += (f if m > 0 else s) == pref[k]
    rej = sum(100 * (1 - per[l]["acc"] / per[l]["n"]) for l in LANGS) / 3
    cond = sum(100 * per[l]["acc_ok"] / per[l]["acc"] for l in LANGS) / 3
    avg = sum(100 * per[l]["avg_ok"] / per[l]["n"] for l in LANGS) / 3
    return rej, cond, avg
ref = {(r["model_key"], r["input"]): r for r in csv.DictReader(open(R / "metrics_by_model_language.csv"))
       if r["scope"] == "full" and r["language"] in ("mean", "equal_weight_mean", "all")}
langs_in = sorted({r["language"] for r in csv.DictReader(open(R / "metrics_by_model_language.csv"))})
out = [f"languages labels in metrics file: {langs_in}"]
worst = 0.0
strict_rows = []
PARSER = "strict"
for m in ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]:
    t = metrics(load(m, "text")); i = metrics(load(m, "image"))
    strict_rows.append(f"strict one-line parser  {m:12s} text rej {t[0]:.2f} cond {t[1]:.2f} | image rerun rej {i[0]:.2f} cond {i[1]:.2f} | image-text rej {i[0]-t[0]:+.2f}")
PARSER = "original"
for m in ["qwen", "qwen3", "gemma", "gemma4", "internvl3_5"]:
    t = metrics(load(m, "text")); i = metrics(load(m, "image"))
    line = f"{m:12s} text rej/cond/avg {t[0]:.4f} {t[1]:.4f} {t[2]:.4f} | image rerun {i[0]:.4f} {i[1]:.4f} {i[2]:.4f} | image-text rej {i[0]-t[0]:+.4f}"
    for inp, x in (("text", t), ("image", i)):
        r = ref.get((m, inp))
        if r:
            dev = max(abs(float(r["rejection_pct"]) - x[0]), abs(float(r["conditional_accuracy_pct"]) - x[1]),
                      abs(float(r["average_accuracy_pct"]) - x[2]))
            worst = max(worst, dev); line += f" | dev vs pipeline ({inp}) {dev:.2e}"
    out.append(line)
out += ["", "sensitivity (point estimates only): strict parser = whole output is exactly one verdict line"] + strict_rows + [""]
out.append(f"max absolute deviation from metrics_by_model_language.csv: {worst:.3e}")
out.append("INDEPENDENT_CHECK " + ("PASS" if worst < 1e-4 and len(ref) >= 10 else "CHECK"))
print("\n".join(out)); (R / "verification/independent_check.log").write_text("\n".join(out) + "\n")
