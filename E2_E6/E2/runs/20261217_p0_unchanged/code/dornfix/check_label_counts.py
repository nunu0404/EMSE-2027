#!/usr/bin/env python3
"""Cross-check of the label-dependent counts (new file, not a copy of an original script).

  check_label_counts.py <run dir> <LABEL_DIR> <suffix>

Recomputes, from raw/<model>__e2_calls.jsonl and $LABEL_DIR/E2_scoring_ONLY.csv only (no e2_lib / e2_analyze code),
the number of pairs accepted-and-correct (same snippet chosen in both code orders with the label placement fixed, and
it is the human-preferred one) and logit-correct (mean over the two code orders of the margin towards the human-
preferred snippet > 0), per model x route x placement x language, and compares them with analysis<suffix>/adoption.csv.
Writes analysis<suffix>/label_count_check.log.
"""
import json, csv, sys, collections
from pathlib import Path
run, labdir, suffix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
key = {r["protocol_pair_id"]: r["human_preference"] for r in csv.DictReader(open(labdir / "E2_scoring_ONLY.csv"))}
lang = {}
for l in open(run / "calls/e2_calls.jsonl"):
    c = json.loads(l); lang[c["meta"]["pair"]] = c["meta"]["language"]
ad = {(r["model"], r["route"], r["label_placement"], r["language"]): r for r in csv.DictReader(open(run / f"analysis{suffix}/adoption.csv"))}
bad = n = 0
log = []
for m in ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]:
    calls = {}
    for l in open(run / f"raw/{m}__e2_calls.jsonl"):
        r = json.loads(l); pair, order, labs, route = r["call_id"].split("|")
        if pair in key: calls[(pair, order, labs, route)] = r
    for route in ("image", "source"):
        for labs, pl in (("AB", "first=A"), ("BA", "first=B")):
            cnt = collections.Counter()
            for pair in key:
                ch, sc = [], collections.defaultdict(list)
                for order in ("AB", "BA"):
                    r = calls[(pair, order, labs, route)]
                    s = r["strict_choice"]
                    first, second = r["first"], r["second"]
                    ch.append(None if s is None else (first if s == labs[0] else second))
                    em = r["effective_margin"]
                    # margin toward the snippet labelled A minus the one labelled B
                    a_snip = first if labs[0] == "A" else second
                    b_snip = second if a_snip == first else first
                    if em is not None:
                        sc[a_snip].append(em); sc[b_snip].append(-em)
                hp = key[pair]
                acc = None not in ch and ch[0] == ch[1]
                for L in (lang[pair], "all"):
                    cnt[(L, "K")] += acc and ch[0] == hp
                    if len(sc[hp]) == 2:
                        v = sum(sc[hp]) / 2
                        cnt[(L, "logit")] += v > 0
            for L in ("java", "python", "cuda", "all"):
                a = ad[(m, route, pl, L)]
                for k, col in (("K", "K_accepted_correct"), ("logit", "logit_correct")):
                    n += 1
                    if cnt[(L, k)] != int(a[col]):
                        bad += 1; log.append(f"MISMATCH {m} {route} {pl} {L} {k} {cnt[(L, k)]} {a[col]}")
log.append(f"labels {labdir}: compared {n} counts, mismatches {bad}")
log.append("LABEL_COUNTS_OK" if bad == 0 else "LABEL_COUNTS_FAILED")
print("\n".join(log)); (run / f"analysis{suffix}/label_count_check.log").write_text("\n".join(log) + "\n")
sys.exit(bad > 0)
