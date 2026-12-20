#!/usr/bin/env python3
"""Test data for e10_analyze.py and e10_independent_check.py (never used for results).
usage: make_synthetic.py OUT_DIR
original screen = the E7 baseline records of the same model (renamed to the E10 call ids), so the replication
check must report identical outputs against that E7 run; mask / shuffle = random verdicts, margins and some
parse failures from a fixed seed."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import hashlib
import json
import random
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
E7 = Path(_REPRO_ROOT + "/E7_rq2_fullgrid_gemma4/runs")
SRC = {"qwen": E7 / "20261217_other_models/raw_qwen", "gemma4": E7 / "20261217_main/raw"}


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1)
    frozen = json.load(open(RUN / "calls/frozen.json"))
    for key, src in SRC.items():
        base = {(r["pair_id"], r["order"]): r for r in map(json.loads, open(src / f"{key}__c07__monokai_dark__fs20__wrap80__lnon.jsonl"))}
        for f in ("c0_original.jsonl", "c1_mask.jsonl", "c2_shuffle.jsonl"):
            recs = []
            for call in map(json.loads, open(RUN / "calls" / f)):
                m = call["meta"]
                if m["condition"] == "original":
                    r = dict(base[(m["pair_id"], m["order"])])
                    r.update(call_id=call["call_id"], condition="original", experiment="E10_glyph_layout")
                else:
                    ch = rng.choice(["A", "A", "B", None]) if rng.random() < 0.97 else None
                    mg = rng.gauss(0.5, 3.0) if rng.random() < 0.98 else None
                    r = dict(call_id=call["call_id"], condition=m["condition"], pair_id=m["pair_id"], language=m["language"],
                             order=m["order"], snippet_first=m["snippet_first"], snippet_second=m["snippet_second"],
                             strict_choice=ch if rng.random() < 0.9 else None, lenient_choice=ch, effective_margin=mg,
                             raw_output=f"FINAL_VERDICT: {ch}", effective_argmax_matches_parsed=True, reached_max_new_tokens=False)
                recs.append(r)
            rng.shuffle(recs)
            with open(out / f"{key}__{f}", "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in recs)
            man = {"model_key": key, "calls_file": f, "calls_sha256": frozen["files"][f]["sha256"],
                   "sessions": [{"status": "complete", "model_revision": "synthetic",
                                 "environment": {"cuda_device_name": "synthetic device", "cuda_visible_devices": "synthetic"}}]}
            (out / f"{key}__{f[:-6]}.manifest.json").write_text(json.dumps(man))
    print("SYNTHETIC_OK", out, hashlib.sha256(b"".join(p.read_bytes() for p in sorted(out.glob("*.jsonl")))).hexdigest()[:12])


if __name__ == "__main__":
    main()
