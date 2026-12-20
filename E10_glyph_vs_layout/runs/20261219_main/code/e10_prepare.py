#!/usr/bin/env python3
"""E10: build the judge calls (CPU only; no rating or gold column is read).

Three screens of the same 3,000 RQ2 pairs (rq2_pairs_3000_seed42.csv), both orders:
  c0_original  package baseline images (monokai_dark__fs20__wrap80__lnon), sha256 from the grid metadata
  c1_mask      images/mask/<rq0_id>.png      (e10_render.py)
  c2_shuffle   images/shuffle/<rq0_id>.png   (e10_render.py)
Prompt and image layout exactly as in E7: [P0 with the language][Code A image:][A][Code B image:][B].
The pilot file holds 10 pairs (java 4, python 3, cuda 3; random.Random(20261219)) x 2 orders x 3 screens
= 60 calls; it is run once per model before the main calls, only to check the pipeline and the time.
Queue: pilots first, then (model, screen) units alternating the two models."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import prep_lib as L  # noqa: E402

PKG = L.PKG
BASE = "monokai_dark__fs20__wrap80__lnon"
SCREENS = ["original", "mask", "shuffle"]
MODELS = ["qwen", "gemma4"]
PILOT = {"java": 4, "python": 3, "cuda": 3}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    checks = json.load(open(RUN / "audit/render_checks.json"))
    assert checks["n_failures"] == 0 and checks["identity_byte_identical"] == 552, "render checks did not pass"
    p0 = L.p0_template()
    pairs = [{k: r[k] for k in ("protocol_pair_id", "snippet_i", "snippet_j", "language")}
             for r in csv.DictReader(open(PKG / "data/pairs/rq2_pairs_3000_seed42.csv"))]
    assert len(pairs) == 3000
    want = {}
    for r in csv.DictReader(open(PKG / "data/render_metadata/grid_render_metadata.csv")):
        if r["condition"] == BASE:
            want[("original", r["rq0_id"])] = (f"images/rq2_rendering_grid/{BASE}/{r['rq0_id']}.png", r["image_sha256"])
    for r in csv.DictReader(open(RUN / "audit/render_metadata.csv")):
        want[(r["condition"], r["rq0_id"])] = (str(RUN / r["image_path"]), r["image_sha256"])
    checked = {}

    def img(screen, sid):
        path, digest = want[(screen, sid)]
        if path not in checked:
            full = PKG / path  # an absolute path stays absolute (core.open_image does the same)
            assert sha256(full) == digest, path
            checked[path] = digest
        return {"type": "image", "path": path, "sha256": digest}

    def calls(screen, subset, prefix=""):
        out = []
        for p in subset:
            for order, (f, s) in (("AB", (p["snippet_i"], p["snippet_j"])), ("BA", (p["snippet_j"], p["snippet_i"]))):
                out.append({"call_id": f"{prefix}{screen}|{p['protocol_pair_id']}|{order}",
                            "meta": {"experiment": "E10_glyph_layout", "condition": screen, "pair_id": p["protocol_pair_id"],
                                     "language": p["language"], "order": order, "snippet_first": f, "snippet_second": s},
                            "content": [{"type": "text", "text": p0.format(language=p["language"])},
                                        {"type": "text", "text": "Code A image:"}, img(screen, f),
                                        {"type": "text", "text": "Code B image:"}, img(screen, s)]})
        return out

    rng = random.Random(20261219)
    pilot_pairs = []
    for lang, n in PILOT.items():
        pilot_pairs += rng.sample([p for p in pairs if p["language"] == lang], n)
    frozen = {"p0_sha256": L.P0_SHA, "pairs_sha256": L.sha256_file(PKG / "data/pairs/rq2_pairs_3000_seed42.csv"),
              "render_metadata_sha256": sha256(RUN / "audit/render_metadata.csv"), "screens": SCREENS, "models": MODELS,
              "pilot_pairs": [p["protocol_pair_id"] for p in pilot_pairs], "files": {}}
    pilot = [c for s in SCREENS for c in calls(s, pilot_pairs, prefix="pilot|")]
    frozen["files"]["pilot.jsonl"] = {"n_calls": len(pilot), "sha256": L.write_jsonl(RUN / "calls/pilot.jsonl", pilot)}
    for n, s in enumerate(SCREENS):
        rows = calls(s, pairs)
        name = f"c{n}_{s}.jsonl"
        frozen["files"][name] = {"n_calls": len(rows), "sha256": L.write_jsonl(RUN / "calls" / name, rows)}
    queue = [f"{m} pilot.jsonl" for m in MODELS] + [f"{m} c{n}_{s}.jsonl" for n, s in enumerate(SCREENS) for m in MODELS]
    (RUN / "calls/queue.txt").write_text("".join(q + "\n" for q in queue))
    frozen["queue"] = queue
    frozen["images_verified"] = len(checked)
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
