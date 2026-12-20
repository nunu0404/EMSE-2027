#!/usr/bin/env python3
"""E10 pilot gate (infrastructure only).  Runs after each pilot unit; once both models' pilot outputs exist it
checks that every pilot call has exactly one record with an output, and writes pilot/PILOT_OK (else PILOT_FAIL).
Parse rates, verdicts and timing are summarised in pilot/pilot_summary.txt but never gate the run: the protocol
does not change with pilot results."""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
P = RUN / "pilot"
MODELS = ["qwen", "gemma4"]


def main():
    if not all((P / f"raw/done__{m}__pilot.jsonl").exists() for m in MODELS):
        print("PILOT_CHECK waiting for the other pilot"); return 0
    want = [json.loads(x)["call_id"] for x in open(RUN / "calls/pilot.jsonl")]
    lines, ok = [], True
    for m in MODELS:
        recs = [json.loads(x) for x in open(P / f"raw/{m}__pilot.jsonl")]
        ids = [r["call_id"] for r in recs]
        good = len(ids) == len(set(ids)) == len(want) and set(ids) == set(want) and all("raw_output" in r for r in recs)
        ok &= good
        man = json.load(open(P / f"raw/{m}__pilot.manifest.json"))
        el = sum(s.get("elapsed_s", 0) for s in man["sessions"]); load = sum(s.get("model_load_s", 0) for s in man["sessions"])
        lines.append(f"{m}: records {len(recs)}/{len(want)} ok={good}; elapsed {el:.0f} s (model load {load:.0f} s) "
                     f"-> {el / max(len(recs), 1):.2f} s/call; peak {max(s.get('peak_memory_mib', 0) for s in man['sessions'])} MiB")
        for scr in ("original", "mask", "shuffle"):
            q = [r for r in recs if r["condition"] == scr]
            lines.append(f"  {scr}: strict parse failures {sum(r['strict_choice'] is None for r in q)}/{len(q)}, "
                         f"lenient {sum(r['lenient_choice'] is None for r in q)}/{len(q)}, "
                         f"max_new_tokens reached {sum(bool(r.get('reached_max_new_tokens')) for r in q)}")
    (P / "pilot_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    (P / ("PILOT_OK" if ok else "PILOT_FAIL")).write_text("\n".join(lines) + "\n")
    print("PILOT_OK" if ok else "PILOT_FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
