#!/usr/bin/env python3
"""E12 run 20261220_bfirst: check that inference is complete and freeze the predictions.

Same checks as ../20261219_three_models/code/e12_freeze.py, per (condition, model): one row per call_id of the frozen
calls file, no duplicates, the calls-file hash in the manifest, one GPU model for all sessions of all files. Writes
raw/FROZEN.json with the SHA-256 of every raw file; an existing FROZEN.json is never overwritten with different hashes.
Usage: e12_freeze.py <condition> [<condition> ...]   (the primary condition is frozen first, on its own)
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
MODELS = ("qwen", "internvl3_5", "gemma4", "gemma", "qwen3")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(conds) -> int:
    frozen_calls = json.loads((RUN / "calls/frozen.json").read_text())
    record = {"conditions": {}}
    gpus = set()
    for cond in conds:
        meta = frozen_calls["conditions"][cond]
        calls_path = RUN / "calls" / meta["file"]
        assert sha(calls_path) == meta["sha256"], f"calls file drift {cond}"
        ids = [json.loads(l)["call_id"] for l in open(calls_path) if l.strip()]
        stem = calls_path.stem
        rec = {"calls_sha256": meta["sha256"], "models": {}}
        for m in MODELS:
            raw = RUN / f"raw/{m}__{stem}.jsonl"
            man_path = RUN / f"raw/{m}__{stem}.manifest.json"
            rows = [json.loads(l) for l in open(raw) if l.strip()]
            got = [r["call_id"] for r in rows]
            if len(got) != len(set(got)) or set(got) != set(ids):
                print(f"FREEZE_FAIL {cond} {m}: rows={len(got)} unique={len(set(got))} expected={len(ids)}")
                return 1
            man = json.loads(man_path.read_text())
            assert man["calls_sha256"] == meta["sha256"]
            sessions = [{"session_id": s["session_id"], "status": s["status"],
                         "calls_written": s.get("calls_written"),
                         "gpu": s["environment"].get("cuda_device_name"),
                         "model_revision": s["model_revision"]} for s in man["sessions"]]
            gpus |= {s["gpu"] for s in sessions}
            err = RUN / f"raw/{m}__{stem}.errors.jsonl"
            rec["models"][m] = {
                "raw_file": raw.name, "raw_sha256": sha(raw), "rows": len(rows),
                "manifest_sha256": sha(man_path), "sessions": sessions,
                "infrastructure_error_lines": sum(1 for _ in open(err)) if err.exists() else 0,
                "strict_valid": sum(r["strict_choice"] in ("A", "B") for r in rows),
                "scores_available": sum(r.get("effective_margin") is not None for r in rows)}
        record["conditions"][cond] = rec
    if len(gpus) != 1:
        print(f"FREEZE_FAIL more than one GPU model across sessions: {sorted(gpus)}")
        return 1
    record["gpu"] = gpus.pop()
    name = "FROZEN_" + "_".join(conds) + ".json"
    out = RUN / "raw" / name
    hashes = {c: {m: record["conditions"][c]["models"][m]["raw_sha256"] for m in MODELS} for c in conds}
    if out.exists():
        old = json.loads(out.read_text())
        same = all(old["conditions"][c]["models"][m]["raw_sha256"] == hashes[c][m] for c in conds for m in MODELS)
        print(f"{name} exists; hashes " + ("identical" if same else "DIFFER - not overwritten"))
        return 0 if same else 1
    record["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    out.write_text(json.dumps(record, indent=2) + "\n")
    print("E12B_FROZEN " + name + " " + json.dumps(hashes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
