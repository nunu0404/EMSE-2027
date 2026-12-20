#!/usr/bin/env python3
"""E12: build the frozen calls file (800 pairs x 2 orders = 1,600 calls per model).

Reads only blinded_inputs/pairs.csv (pair, X, Y) and images/images.csv.  Never reads
heldout.csv or the original CSVs.  Layout = the paper's RQ1 image route, A first:
  [P0(language=java)] ["Code A image:"] [image of A] ["Code B image:"] [image of B]
order XY: A = X, B = Y;  order YX: A = Y, B = X.
Calls are listed pair by pair (XY then YX) in pairs.csv order, so the first 40 calls
are the first 20 pairs and serve as the throughput pilot.
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import prep_lib as L  # noqa: E402


def main():
    p0 = L.p0_template()
    pairs = list(csv.DictReader(open(RUN / "blinded_inputs/pairs.csv", newline="")))
    images = {r["method"]: r for r in csv.DictReader(open(RUN / "images/images.csv", newline=""))}
    assert len(pairs) == 800 and len(images) == 80
    for m, r in images.items():
        assert L.sha256_file(r["image_path"]) == r["image_sha256"], m
    calls = []
    for p in pairs:
        for order, (a, b) in (("XY", (p["X"], p["Y"])), ("YX", (p["Y"], p["X"]))):
            content = [{"type": "text", "text": p0.format(language="java")}]
            for label, mid in (("A", a), ("B", b)):
                content.append({"type": "text", "text": f"Code {label} image:"})
                content.append({"type": "image", "path": images[mid]["image_path"],
                                "sha256": images[mid]["image_sha256"]})
            calls.append({"call_id": f"{p['pair']}|{order}",
                          "meta": {"experiment": "E12", "pair": p["pair"], "order": order,
                                   "X": p["X"], "Y": p["Y"], "A_method": a, "B_method": b,
                                   "label_first": "A"},
                          "content": content})
    sha = L.write_jsonl(RUN / "calls/e12_calls.jsonl", calls)
    frozen = {"calls_sha256": sha, "n_calls": len(calls), "p0_sha256": L.P0_SHA,
              "pairs_sha256": L.sha256_file(RUN / "blinded_inputs/pairs.csv"),
              "code_json_sha256": L.sha256_file(RUN / "blinded_inputs/code.json"),
              "images_csv_sha256": L.sha256_file(RUN / "images/images.csv"),
              "pilot": "first 40 calls = first 20 pairs x 2 orders (run with LIMIT=40)"}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
