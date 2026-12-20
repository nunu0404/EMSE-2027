#!/usr/bin/env python3
"""Five-judge table of E12: the unchanged results of run 20261218_main (Qwen2.5-VL-7B, InternVL3.5-8B) next to the
three judges of this run. Checks both runs' raw files against their raw/FROZEN.json first. No new statistic.
Writes analysis/five_models_{summary,per_participant_spread,leave_one_method_out_range}.csv; prints E12_FIVE_OK."""
import csv
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
MAIN = RUN.parent / "20261218_main"
PARTS = ((MAIN, ("qwen", "internvl3_5")), (RUN, ("gemma4", "gemma", "qwen3")))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    for run, models in PARTS:
        frozen = json.loads((run / "raw/FROZEN.json").read_text())
        for m in models:
            if sha(run / f"raw/{m}__e12_calls.jsonl") != frozen["models"][m]["raw_sha256"]:
                print(f"E12_FIVE_FAIL raw file of {m} in {run.name} differs from FROZEN.json")
                return 1
    for name in ("summary", "per_participant_spread", "leave_one_method_out_range"):
        rows, cols = [], None
        for run, models in PARTS:
            with open(run / f"analysis/{name}.csv", newline="") as f:
                r = list(csv.DictReader(f))
            assert {x["model"] for x in r} == set(models), (name, run.name)
            cols = cols or list(r[0])
            assert list(r[0]) == cols, name
            rows += [{"run": run.name, **x} for x in r]
        with open(RUN / f"analysis/five_models_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["run"] + cols, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"five_models_{name}.csv: {len(rows)} rows")
    print("E12_FIVE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
