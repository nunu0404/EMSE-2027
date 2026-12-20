#!/usr/bin/env python3
"""E7: Gemma4-12B on the full RQ2 rendering grid (17 conditions x 3,000 pairs x 2 orders = 102,000 calls).
Same pairs, images, prompt (unmodified P0) and image layout as the archived full grid of Qwen2.5-VL / InternVL3.
Every image is verified against the sha256 in the package render metadata.  No rating or gold column is read
into the calls.  One calls file per condition; the queue lists the seven conditions Gemma4 never ran first, then the ten
already archived (reduced grid), which are re-run on the same device."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import csv, hashlib, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, _REPRO_ROOT + "/E2_E6/common")
import prep_lib as L
PKG = L.PKG
BASE = "monokai_dark__fs20__wrap80__lnon"
GRID = [f"{t}__fs{f}__wrap{w}__lnon" for t in ("monokai_dark", "friendly_light", "mono_light")
        for f in (20, 24) for w in (80, 60)]
PERT = ["no_indent", "no_blank_lines", "gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"]
ARCHIVED = {BASE, "monokai_dark__fs20__wrap60__lnon", "monokai_dark__fs24__wrap80__lnon",
            "friendly_light__fs20__wrap80__lnon", "mono_light__fs20__wrap80__lnon", *PERT}
NEW = [c for c in GRID if c not in ARCHIVED]
OLD = [c for c in GRID + PERT if c in ARCHIVED]


def main():
    assert len(NEW) == 7 and len(OLD) == 10
    p0 = L.p0_template()
    pairs = [{k: r[k] for k in ("protocol_pair_id", "snippet_i", "snippet_j", "language")}
             for r in csv.DictReader(open(PKG / "data/pairs/rq2_pairs_3000_seed42.csv"))]
    assert len(pairs) == 3000
    sha = {}
    for fam, f in (("rq2_rendering_grid", "grid_render_metadata.csv"), ("rq2_perturbation", "perturbation_render_metadata.csv")):
        for r in csv.DictReader(open(PKG / "data/render_metadata" / f)):
            sha[(fam, r["condition"], r["rq0_id"])] = r["image_sha256"]
    ids = {k[2] for k in sha}
    assert all(sha[("rq2_rendering_grid", BASE, i)] == sha[("rq2_perturbation", "baseline", i)] for i in ids)
    checked = {}

    def img(cond, sid):
        fam = "rq2_perturbation" if cond in PERT else "rq2_rendering_grid"
        rel = f"images/{fam}/{cond}/{sid}.png"
        if rel not in checked:
            h = hashlib.sha256((PKG / rel).read_bytes()).hexdigest()
            assert h == sha[(fam, cond, sid)], rel
            checked[rel] = h
        return {"type": "image", "path": rel, "sha256": checked[rel]}

    def calls_for(cond):
        out = []
        for p in pairs:
            for order, (f, s) in (("AB", (p["snippet_i"], p["snippet_j"])), ("BA", (p["snippet_j"], p["snippet_i"]))):
                out.append({"call_id": f"{cond}|{p['protocol_pair_id']}|{order}",
                            "meta": {"experiment": "E7_rq2_fullgrid", "condition": cond, "pair_id": p["protocol_pair_id"],
                                     "language": p["language"], "order": order, "snippet_first": f, "snippet_second": s,
                                     "archived_for_gemma4": cond in ARCHIVED},
                            "content": [{"type": "text", "text": p0.format(language=p["language"])},
                                        {"type": "text", "text": "Code A image:"}, img(cond, f),
                                        {"type": "text", "text": "Code B image:"}, img(cond, s)]})
        return out

    frozen = {"p0_sha256": L.P0_SHA, "pairs_sha256": L.sha256_file(PKG / "data/pairs/rq2_pairs_3000_seed42.csv"),
              "new_conditions": NEW, "archived_conditions": OLD, "queue_order": NEW + OLD, "files": {}}
    for n, cond in enumerate(NEW + OLD):
        rows = calls_for(cond)
        name = f"c{n:02d}__{cond}.jsonl"
        frozen["files"][name] = {"n_calls": len(rows), "sha256": L.write_jsonl(RUN / "calls" / name, rows)}
    (RUN / "calls/queue.txt").write_text("".join(k + "\n" for k in frozen["files"]))
    frozen["images_verified"] = len(checked)
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n"); print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
