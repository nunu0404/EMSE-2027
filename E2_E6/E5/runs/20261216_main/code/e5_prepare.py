#!/usr/bin/env python3
"""E5: build the frozen calls file (300 sources x 7 factors x 2 orders = 4,200 calls,
original RQ1 image layout, unmodified P0)."""
import csv, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E5 = RUN.parents[1]
sys.path.insert(0, str(E5.parent / "common"))
import prep_lib as L


def main():
    inv = L.inventory(E5)
    p0 = L.p0_template()
    jobs = list(csv.DictReader(open(E5 / "jobs.csv")))
    assert len(jobs) == 4200
    calls = []
    for j in jobs:
        content = [{"type": "text", "text": p0.format(language=j["language"])}]
        for label, rel in (("A", j["first_path"]), ("B", j["second_path"])):
            content.append({"type": "text", "text": f"Code {label} image:"})
            content.append({"type": "image", "path": rel, "sha256": inv[rel]})
        calls.append({"call_id": f"{j['source_id']}|{j['factor']}|{j['order']}",
                      "meta": {"experiment": "E5", "source_id": j["source_id"],
                               "language": j["language"], "factor": j["factor"],
                               "order": j["order"]},
                      "content": content})
    sha = L.write_jsonl(RUN / "calls/e5_calls.jsonl", calls)
    frozen = {"calls_sha256": sha, "n_calls": len(calls), "p0_sha256": L.P0_SHA,
              "jobs_sha256": L.sha256_file(E5 / "jobs.csv")}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
