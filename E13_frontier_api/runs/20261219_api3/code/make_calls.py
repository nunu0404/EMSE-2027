#!/usr/bin/env python3
"""E13: build the frozen call file (883 pairs x 6 conditions x 2 code orders = 10,596 calls).

No call content is written by hand: every message is copied from a frozen call file of an earlier experiment.
  base      E2 P0 run, route image, first label A   (byte-identical to the E7 grid base condition)
  source    E2 P0 run, route source, first label A  (string-identical to the E1 text prompt)
  labelswap E2 P0 run, route image, first label B   (first-shown snippet carries the letter B)
  blur4     base message with both images replaced by rq2_perturbation/gaussian_sigma_4;
            must equal the E7 grid call of the same presentation (c16) byte for byte
  wrap60    base message with both images replaced by monokai_dark__fs20__wrap60__lnon;
            must equal the E7 grid call of the same presentation (c08) byte for byte
  repeat    exact copy of the base message (second, independent request)
Outputs: calls/e13_calls.jsonl (queue order = seeded shuffle), calls/pilot_ids.txt, calls/frozen.json
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
EXP = Path(_REPRO_ROOT + "")
PKG = EXP / "original_archive"
E2CALLS = EXP / "E2_E6/E2/runs/20261217_p0_unchanged/calls/e2_calls.jsonl"
E2FROZEN = EXP / "E2_E6/E2/runs/20261217_p0_unchanged/calls/frozen.json"
GRID = EXP / "E7_rq2_fullgrid_gemma4/runs/20261217_main/calls"
PAIRS = EXP / "labels_dorn_corrected/E2_scoring_ONLY.csv"
JOBS = EXP / "E2_E6/E2/jobs.csv"
BASE_DIR = "images/rq2_rendering_grid/monokai_dark__fs20__wrap80__lnon"
SWAP = {"blur4": ("images/rq2_perturbation/gaussian_sigma_4", "c16__gaussian_sigma_4.jsonl"),
        "wrap60": ("images/rq2_rendering_grid/monokai_dark__fs20__wrap60__lnon",
                   "c08__monokai_dark__fs20__wrap60__lnon.jsonl")}
CONDITIONS = ["base", "source", "labelswap", "blur4", "wrap60", "repeat"]
QUEUE_SEED = 42
PILOT_SEED = 42
PILOT_N = {"java": 7, "python": 7, "cuda": 6}
P0_SHA = "1eb486ba7a7f1908b4279446aec106117fd209d410f7309ca2c5a64bcb978ae1"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    fr = json.loads(E2FROZEN.read_text())
    assert sha_file(E2CALLS) == fr["calls_sha256"], "E2 call file drift"
    assert fr["p0_sha256"] == P0_SHA
    gfr = json.loads((GRID / "frozen.json").read_text())
    for _, f in SWAP.values():
        assert sha_file(GRID / f) == gfr["files"][f]["sha256"], f"grid call file drift {f}"
    assert sha_file(GRID / "c07__monokai_dark__fs20__wrap80__lnon.jsonl") == \
        gfr["files"]["c07__monokai_dark__fs20__wrap80__lnon.jsonl"]["sha256"]

    pairs = [r["protocol_pair_id"] for r in csv.DictReader(open(PAIRS))]
    assert len(pairs) == 883 and len(set(pairs)) == 883
    pairset = set(pairs)
    e2 = {}
    for line in open(E2CALLS):
        r = json.loads(line)
        if r["meta"]["pair"] in pairset:
            e2[r["call_id"]] = r
    assert len(e2) == 883 * 8
    jobs = {(r["pair"], r["order"]): r for r in csv.DictReader(open(JOBS))}

    # grid calls indexed by their content, for the byte-for-byte check of blur4 / wrap60 (and base vs c07)
    def grid_index(fname):
        idx = {}
        for line in open(GRID / fname):
            r = json.loads(line)
            idx[json.dumps(r["content"], sort_keys=True)] = r["call_id"]
        return idx
    gidx = {k: grid_index(f) for k, (_, f) in SWAP.items()}
    gidx["base"] = grid_index("c07__monokai_dark__fs20__wrap80__lnon.jsonl")

    calls = []
    for pair in pairs:
        for order in ("AB", "BA"):
            j = jobs[(pair, order)]
            src = {"base": e2[f"{pair}|{order}|AB|image"], "source": e2[f"{pair}|{order}|AB|source"],
                   "labelswap": e2[f"{pair}|{order}|BA|image"]}
            for cond in CONDITIONS:
                if cond in ("base", "source", "labelswap"):
                    s = src[cond]
                    content = s["content"]
                    origin = f"E2_p0_unchanged:{s['call_id']}"
                elif cond == "repeat":
                    content = src["base"]["content"]
                    origin = f"E2_p0_unchanged:{src['base']['call_id']} (repeat)"
                else:
                    new_dir, _ = SWAP[cond]
                    content = []
                    for b in src["base"]["content"]:
                        if b["type"] == "image":
                            assert b["path"].startswith(BASE_DIR + "/")
                            p = new_dir + "/" + Path(b["path"]).name
                            content.append({"type": "image", "path": p, "sha256": sha_file(PKG / p)})
                        else:
                            content.append(dict(b))
                    origin = None
                key = json.dumps(content, sort_keys=True)
                if cond in gidx:
                    gid = gidx[cond].get(key)
                    assert gid is not None, f"{cond} {pair} {order}: no byte-identical E7 grid call"
                    if origin is None:
                        origin = f"E7_grid:{gid}"
                    else:
                        origin += f" == E7_grid:{gid}"
                first_label = "B" if cond == "labelswap" else "A"
                meta = {"experiment": "E13_frontier_api", "condition": cond, "pair": pair,
                        "language": j["language"], "order": order, "first": j["first"], "second": j["second"],
                        "first_label": first_label, "second_label": "A" if first_label == "B" else "B",
                        "route": "source" if cond == "source" else "image", "origin": origin}
                for b in content:
                    if b["type"] == "image":
                        assert sha_file(PKG / b["path"]) == b["sha256"], b["path"]
                calls.append({"call_id": f"{pair}|{cond}|{order}", "meta": meta, "content": content})

    assert len(calls) == 883 * 6 * 2 and len({c["call_id"] for c in calls}) == len(calls)
    # label printed before each image follows the meta
    for c in calls:
        labels = [b["text"] for b in c["content"] if b["type"] == "text" and b["text"].startswith("Code ")]
        if c["meta"]["route"] == "image":
            assert labels == [f"Code {c['meta']['first_label']} image:", f"Code {c['meta']['second_label']} image:"], c["call_id"]
            imgs = [Path(b["path"]).stem for b in c["content"] if b["type"] == "image"]
            assert imgs == [c["meta"]["first"], c["meta"]["second"]], c["call_id"]
        else:
            assert len(c["content"]) == 1 and c["content"][0]["type"] == "text"
    rnd = random.Random(QUEUE_SEED)
    rnd.shuffle(calls)

    out = RUN / "calls/e13_calls.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; frozen call files are never overwritten")
    with open(out, "w") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # pilot: 20 pairs (7 java, 7 python, 6 cuda), seeded, all 12 calls of each pair
    lang = {p: jobs[(p, "AB")]["language"] for p in pairs}
    prnd = random.Random(PILOT_SEED)
    pilot = []
    for L, n in PILOT_N.items():
        pilot += prnd.sample(sorted(p for p in pairs if lang[p] == L), n)
    (RUN / "calls/pilot_ids.txt").write_text("\n".join(sorted(pilot)) + "\n")

    frozen = {"n_calls": len(calls), "calls_sha256": sha_file(out),
              "by_condition": dict(Counter(c["meta"]["condition"] for c in calls)),
              "by_language_pairs": dict(Counter(lang.values())),
              "pairs_file": str(PAIRS), "pairs_file_sha256": sha_file(PAIRS),
              "e2_calls_sha256": fr["calls_sha256"], "p0_sha256": P0_SHA,
              "grid_files": {k: gfr["files"][f]["sha256"] for k, (_, f) in SWAP.items()},
              "queue_seed": QUEUE_SEED, "pilot_pairs": sorted(pilot), "pilot_seed": PILOT_SEED,
              "distinct_images": len({b["path"] for c in calls for b in c["content"] if b["type"] == "image"})}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=1) + "\n")
    print(json.dumps(frozen, indent=1))
    print("MAKE_CALLS_OK")


if __name__ == "__main__":
    main()
