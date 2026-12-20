#!/usr/bin/env python3
"""E12: check that inference is complete and freeze the predictions.

Run before anything reads heldout.csv.  Checks per model: one row per call_id of the
frozen calls file, no duplicates, the calls-file hash in the manifest, one GPU model
for all sessions.  Writes raw/FROZEN.json with the SHA-256 of every raw file.  An
existing FROZEN.json is never overwritten with different hashes.
"""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
MODELS = ("gemma4", "gemma", "qwen3")  # run 20261219_three_models; the only change from run 20261218_main


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    frozen_calls = json.loads((RUN / "calls/frozen.json").read_text())
    calls_path = RUN / "calls/e12_calls.jsonl"
    assert sha(calls_path) == frozen_calls["calls_sha256"], "calls file drift"
    ids = [json.loads(l)["call_id"] for l in open(calls_path) if l.strip()]
    record = {"calls_sha256": frozen_calls["calls_sha256"], "models": {}}
    gpus = set()
    for m in MODELS:
        raw = RUN / f"raw/{m}__e12_calls.jsonl"
        man_path = RUN / f"raw/{m}__e12_calls.manifest.json"
        rows = [json.loads(l) for l in open(raw) if l.strip()]
        got = [r["call_id"] for r in rows]
        if len(got) != len(set(got)) or set(got) != set(ids):
            print(f"FREEZE_FAIL {m}: rows={len(got)} unique={len(set(got))} expected={len(ids)}")
            return 1
        man = json.loads(man_path.read_text())
        assert man["calls_sha256"] == frozen_calls["calls_sha256"]
        sessions = [{"session_id": s["session_id"], "status": s["status"],
                     "calls_written": s.get("calls_written"),
                     "gpu": s["environment"].get("cuda_device_name"),
                     "model_revision": s["model_revision"]} for s in man["sessions"]]
        gpus |= {s["gpu"] for s in sessions}
        err = RUN / f"raw/{m}__e12_calls.errors.jsonl"
        record["models"][m] = {
            "raw_file": raw.name, "raw_sha256": sha(raw), "rows": len(rows),
            "manifest_sha256": sha(man_path), "sessions": sessions,
            "infrastructure_error_lines": sum(1 for _ in open(err)) if err.exists() else 0,
            "strict_valid": sum(r["strict_choice"] in ("A", "B") for r in rows),
            "scores_available": sum(r.get("effective_margin") is not None for r in rows)}
    if len(gpus) != 1:
        print(f"FREEZE_FAIL more than one GPU model across sessions: {sorted(gpus)}")
        return 1
    record["gpu"] = gpus.pop()
    out = RUN / "raw/FROZEN.json"
    if out.exists():
        old = json.loads(out.read_text())
        same = all(old["models"][m]["raw_sha256"] == record["models"][m]["raw_sha256"] for m in MODELS)
        print("FROZEN.json exists; hashes " + ("identical" if same else "DIFFER - not overwritten"))
        return 0 if same else 1
    record["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
    out.write_text(json.dumps(record, indent=2) + "\n")
    print("E12_FROZEN " + json.dumps({m: record["models"][m]["raw_sha256"] for m in MODELS}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
