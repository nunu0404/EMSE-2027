#!/usr/bin/env python3
"""Amendment Q1: prepare the rerun of the OCR routes (rapid, easy, easy_pre) of repeats 1 and 2.
Moves raw_rep{1,2}/ to raw_rep{1,2}_container_nolibgl/ and raw/ to raw_merged_container_nolibgl/ (kept unchanged),
then writes new raw_rep{1,2}/ holding the rows of the valid routes only (image, source, self; lines byte-copied):
pair_calls.jsonl, transcripts.jsonl, errors.jsonl, and manifest.json with the container session kept but its
route_events of the three failed routes removed (listed under q1_removed_route_events). Writes logs/q1_prepare.json."""
import hashlib, json, shutil
from pathlib import Path
R = Path(__file__).resolve().parents[1]
FAILED = {"rapid", "easy", "easy_pre"}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
rep_log = {}
assert not (R / "raw_merged_container_nolibgl").exists()
shutil.move(str(R / "raw"), str(R / "raw_merged_container_nolibgl"))
for rep in (1, 2):
    old, new = R / f"raw_rep{rep}_container_nolibgl", R / f"raw_rep{rep}"
    assert not old.exists()
    shutil.move(str(new), str(old)); new.mkdir()
    info = {"moved_to": old.name, "kept": {}, "dropped": {}}
    for f in ("pair_calls.jsonl", "transcripts.jsonl", "errors.jsonl"):
        if not (old / f).exists():
            continue
        lines = (old / f).read_bytes().splitlines(keepends=True)
        keep = [l for l in lines if l.strip() and json.loads(l).get("route") not in FAILED]
        (new / f).write_bytes(b"".join(keep))
        info["kept"][f], info["dropped"][f] = len(keep), len([l for l in lines if l.strip()]) - len(keep)
    man = json.loads((old / "manifest.json").read_text())
    assert len(man["sessions"]) == 1 and man["sessions"][0]["status"] == "complete"
    s = man["sessions"][0]
    s["q1_removed_route_events"] = [e for e in s["route_events"] if e.get("route") in FAILED]
    s["route_events"] = [e for e in s["route_events"] if e.get("route") not in FAILED]
    s["q1_note"] = ("container session: rapid, easy, easy_pre failed (ImportError libGL.so.1); their rows and route "
                    "events are removed here and rerun on a Slurm 48 GB slice (amendment Q1)")
    (new / "manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    info["source_sha256"] = {f: sha(old / f) for f in ("pair_calls.jsonl", "transcripts.jsonl", "manifest.json")}
    rep_log[rep] = info
(R / "logs/q1_prepare.json").write_text(json.dumps(rep_log, indent=2) + "\n")
print("Q1_PREPARE_OK " + json.dumps(rep_log))
