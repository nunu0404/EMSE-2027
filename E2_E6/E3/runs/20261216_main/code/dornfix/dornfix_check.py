#!/usr/bin/env python3
"""dornfix independent check (separate code, no import of e3_analyze / stats).
Reads the label file in $LABEL_DIR, the raw verdicts (derived_plus/pair_calls.jsonl) and jobs.csv directly and checks
the outputs in analysis_plus$DORNFIX_SUFFIX/ and analysis$DORNFIX_SUFFIX/:
 1. pair set of pair_level.csv == pairs of the label file; human_preference and difficulty copied exactly
 2. K/N, V/N, K/V point estimates per route x language and equal-weight mean recomputed from the raw responses
 3. route - image K/N point estimates; Holm over the five frozen routes recomputed from p_boot
 4. the six frozen routes in analysis$S/summary.csv and contrasts.csv equal those in analysis_plus$S/
 5. against the existing outputs: Python and CUDA pair outcomes unchanged; Java rows differ only where the label changed
Writes dornfix_check.log into analysis_plus$S/.  Prints DORNFIX_CHECK_OK or DORNFIX_CHECK_FAIL."""
import csv, json, os, re
from collections import defaultdict
from pathlib import Path

RUN = Path(__file__).resolve().parents[2]
E3 = RUN.parents[1]
S = os.environ["DORNFIX_SUFFIX"]
LAB = Path(os.environ["LABEL_DIR"]) / "E3_scoring_ONLY.csv"
FROZEN = ["source", "rapid", "easy", "easy_pre", "self"]
LANGS = ["java", "python", "cuda"]
PAT = re.compile(r"FINAL_VERDICT: ([AB])")
csv.field_size_limit(10**9)
out, fails = [], []


def check(cond, msg):
    out.append(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


lab = {r["protocol_pair_id"]: r for r in csv.DictReader(open(LAB))}
lang = {j["pair"]: j["language"] for j in csv.DictReader(open(E3 / "jobs.csv"))}
pl = list(csv.DictReader(open(RUN / f"analysis_plus{S}/pair_level.csv", newline="", encoding="utf-8")))

# 1 ------------------------------------------------------------------ pair set and copied labels
check({r["pair"] for r in pl} == set(lab), f"pair set of pair_level == label file ({len(lab)} pairs)")
check(all(r["human_preference"] == lab[r["pair"]]["human_preference"] and r["difficulty"] == lab[r["pair"]]["difficulty"]
          for r in pl), "human_preference and difficulty in pair_level equal the label file")

# 2 ------------------------------------------------------------------ recount from raw verdicts
acc = defaultdict(lambda: defaultdict(list))   # (route) -> pair -> list of (V, K) over repeats
for line in open(RUN / "derived_plus/pair_calls.jsonl"):
    r = json.loads(line)
    if r["pair"] not in lab:
        continue
    v = k = 0
    if r.get("judgeable", True) and r.get("AB") and r.get("BA"):
        a, b = (PAT.fullmatch(r[o]["raw_output"].strip()) for o in ("AB", "BA"))
        if a and b:
            ca = r["X"] if a.group(1) == "A" else r["Y"]
            cb = r["Y"] if b.group(1) == "A" else r["X"]
            if ca == cb:
                v, k = 1, int(ca == lab[r["pair"]]["human_preference"])
    acc[r["route"]][r["pair"]].append((v, k))
mine = {}
for ro, d in acc.items():
    check(len(d) == len(lab) and all(len(x) == 3 for x in d.values()), f"{ro}: {len(d)} pairs x 3 repeats in raw")
    for L in LANGS:
        ps = [p for p in d if lang[p] == L]
        V = sum(sum(x[0] for x in d[p]) / 3 for p in ps); K = sum(sum(x[1] for x in d[p]) / 3 for p in ps)
        mine[(ro, L)] = {"N_pairs": len(ps), "K_over_N": 100 * K / len(ps), "V_over_N": 100 * V / len(ps),
                         "K_over_V": 100 * K / V}
    mine[(ro, "mean")] = {m: sum(mine[(ro, L)][m] for L in LANGS) / 3 for m in ("K_over_N", "V_over_N", "K_over_V")}
    mine[(ro, "mean")]["N_pairs"] = sum(mine[(ro, L)]["N_pairs"] for L in LANGS)
summ = {(r["route"], r["language"]): r for r in csv.DictReader(open(RUN / f"analysis_plus{S}/summary.csv"))}
dev = 0.0
for key, m in mine.items():
    for c, v in m.items():
        dev = max(dev, abs(float(summ[key][c]) - v))
check(set(summ) == set(mine) and dev < 1e-9, f"K/N, V/N, K/V, N_pairs of {len(mine)} route x language cells recomputed "
      f"from raw verdicts and the label file; max |dev| {dev:.2e}")

# 3 ------------------------------------------------------------------ contrasts and Holm
con = {(r["route"], r["language"]): r for r in csv.DictReader(open(RUN / f"analysis_plus{S}/contrasts.csv"))}
dev = max(abs(float(con[(ro, L)]["estimate"]) - (mine[(ro, L)]["K_over_N"] - mine[("image", L)]["K_over_N"]))
          for (ro, L) in con)
check(dev < 1e-9, f"route - image K/N point estimates ({len(con)} cells); max |dev| {dev:.2e}")
p = {ro: float(con[(ro, "mean")]["p_boot"]) for ro in FROZEN}
order = sorted(p, key=p.get); run, holm = 0.0, {}
for i, ro in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * p[ro])); holm[ro] = run
dev = max(abs(float(con[(ro, "mean")]["p_holm_family5"]) - holm[ro]) for ro in FROZEN)
check(dev < 1e-12 and all(con[(ro, "mean")]["p_holm_family5"] == "" for ro in ("self_strip", "tess") if (ro, "mean") in con),
      f"Holm over the five frozen routes recomputed; post hoc routes outside the family; max |dev| {dev:.2e}")

# 4 ------------------------------------------------------------------ frozen six routes: analysis$S == analysis_plus$S
for f in ("summary.csv", "contrasts.csv"):
    a = [r for r in csv.DictReader(open(RUN / f"analysis{S}/{f}"))]
    b = [r for r in csv.DictReader(open(RUN / f"analysis_plus{S}/{f}")) if r["route"] not in ("self_strip", "tess")]
    check(a == b, f"analysis{S}/{f} == six frozen routes of analysis_plus{S}/{f} ({len(a)} rows)")

# 5 ------------------------------------------------------------------ against the existing outputs
old = {(r["repeat"], r["route"], r["pair"]): r for r in csv.DictReader(open(RUN / "analysis_plus/pair_level.csv", newline="", encoding="utf-8"))}
orig_lab = {r["protocol_pair_id"]: r for r in csv.DictReader(open(E3 / "scoring_ONLY.csv"))}
same_pc = all(r["outcome"] == old[(r["repeat"], r["route"], r["pair"])]["outcome"] and r["K"] == old[(r["repeat"], r["route"], r["pair"])]["K"]
              and r["logit_correct"] == old[(r["repeat"], r["route"], r["pair"])]["logit_correct"]
              for r in pl if r["language"] != "java")
check(same_pc, "Python and CUDA: outcome, K and logit_correct identical to the existing analysis_plus/pair_level.csv")
chg = {p for p in lab if lab[p]["human_preference"] != orig_lab[p]["human_preference"]}
bad = [r["pair"] for r in pl if r["language"] == "java" and (r["pair"] not in chg) and
       (r["K"], r["logit_correct"]) != (old[(r["repeat"], r["route"], r["pair"])]["K"], old[(r["repeat"], r["route"], r["pair"])]["logit_correct"])]
check(not bad and all(r["outcome"] == old[(r["repeat"], r["route"], r["pair"])]["outcome"] for r in pl),
      f"Java: K / logit_correct change only in the {len(chg)} pairs whose preference changed; outcomes (acceptance) unchanged")
flip = [r for r in pl if r["pair"] in chg]
ok = all(int(r["K"]) == (int(r["accepted"]) - int(old[(r["repeat"], r["route"], r["pair"])]["K"])) and
         int(r["logit_correct"]) == ((1 - int(old[(r["repeat"], r["route"], r["pair"])]["logit_correct"])) if r["logit_status"] == "ok" else 0)
         for r in flip)
check(ok, f"Java pairs with changed preference ({len(flip)} route x repeat rows): K = accepted - old K, "
      f"logit_correct = 1 - old (0 for tie/missing)")
out.append(f"pairs: label file {len(lab)} (dropped vs original {len(set(orig_lab) - set(lab))}, "
           f"preference changed {len(chg)}); per language {[sum(lang[p] == L for p in lab) for L in LANGS]}")
out.append("DORNFIX_CHECK_OK" if not fails else "DORNFIX_CHECK_FAIL")
print("\n".join(out))
(RUN / f"analysis_plus{S}/dornfix_check.log").write_text("\n".join(out) + "\n")
