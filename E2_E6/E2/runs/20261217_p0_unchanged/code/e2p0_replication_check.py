#!/usr/bin/env python3
"""Cells with first label = A are the paper's / E1's calls.  Compare them call by call with the E1 records made
on the same GPU size (image re-run and text): raw output, verdict logits, input-id hash (text) and pixel hash."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import json, csv, sys
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
E1 = Path(_REPRO_ROOT + "/E1_text_vs_image/results/raw")
rows = []
for m in ["qwen", "gemma4", "qwen3", "gemma", "internvl3_5"]:
    p = RUN / f"raw/{m}__e2_calls.jsonl"
    if not p.exists(): continue
    new = {}
    for l in open(p):
        r = json.loads(l); pair, order, labs, route = r["call_id"].split("|")
        if labs == "AB": new[(pair, order, route)] = r
    for route, stem in (("image", "image"), ("source", "text")):
        ref = {}
        for o in ("AB", "BA"):
            for l in open(E1 / m / f"{stem}_{o}.jsonl"):
                r = json.loads(l)
                if (r["protocol_pair_id"], o, route) in new: ref[(r["protocol_pair_id"], o, route)] = r
        keys = [k for k in new if k[2] == route]
        n = len(keys); found = sum(k in ref for k in keys)
        cmp = [(new[k], ref[k]) for k in keys if k in ref]
        mk = lambda r: r.get("effective_margin") if r.get("effective_margin") is not None else r.get("margin")
        row = {"model": m, "route": route, "cells_first_A": n, "found_in_E1": found,
               "raw_output_identical": sum(a["raw_output"] == b["raw_output"] for a, b in cmp),
               "logits_identical": sum((a.get("logit_A"), a.get("logit_B")) == (b.get("logit_A"), b.get("logit_B")) for a, b in cmp),
               "margin_identical": sum(mk(a) == mk(b) for a, b in cmp),
               "input_ids_hash_identical": sum(a.get("input_ids_sha256") == b.get("input_ids_sha256") for a, b in cmp if b.get("input_ids_sha256")),
               "input_ids_hash_available": sum(1 for a, b in cmp if b.get("input_ids_sha256"))}
        rows.append(row)
out = RUN / "audit"; out.mkdir(exist_ok=True)
with open(out / "replication_vs_E1.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
