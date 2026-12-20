#!/usr/bin/env python3
"""Blur sigma 1 / 2 calls for the 300 E5 sources (1,200 calls per model-independent file)."""
import csv, hashlib, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]; E5 = RUN.parents[1]
sys.path.insert(0, str(E5.parent / "common"))
import prep_lib as L
PKG = L.PKG


def main():
    p0 = L.p0_template()
    src = [(j["source_id"], j["language"], j["first_path"]) for j in csv.DictReader(open(E5 / "jobs.csv"))
           if j["factor"] == "gaussian_sigma_4" and j["order"] == "AB"]
    assert len(src) == 300 and len({s[0] for s in src}) == 300
    meta = {}
    for f in ("grid_render_metadata.csv", "perturbation_render_metadata.csv"):
        for r in csv.DictReader(open(PKG / "data/render_metadata" / f)):
            meta[(r["condition"], r["rq0_id"])] = r["image_sha256"]
    seen = {}

    def img(rel, cond, sid):
        if rel not in seen:
            h = hashlib.sha256((PKG / rel).read_bytes()).hexdigest(); assert h == meta[(cond, sid)], rel; seen[rel] = h
        return {"type": "image", "path": rel, "sha256": seen[rel]}

    calls = []
    for sid, lang, base in src:
        assert base == f"images/rq2_rendering_grid/monokai_dark__fs20__wrap80__lnon/{sid}.png"
        for sg in ("gaussian_sigma_1", "gaussian_sigma_2"):
            ch = f"images/rq2_perturbation/{sg}/{sid}.png"
            b, c = img(base, "monokai_dark__fs20__wrap80__lnon", sid), img(ch, sg, sid)
            assert b["sha256"] != c["sha256"]
            for order, (f, s) in (("AB", (b, c)), ("BA", (c, b))):
                calls.append({"call_id": f"{sid}|{sg}|{order}",
                              "meta": {"experiment": "E5_blur12", "source_id": sid, "language": lang, "factor": sg, "order": order},
                              "content": [{"type": "text", "text": p0.format(language=lang)},
                                          {"type": "text", "text": "Code A image:"}, f,
                                          {"type": "text", "text": "Code B image:"}, s]})
    sha = L.write_jsonl(RUN / "calls/e5b_calls.jsonl", calls)
    fr = {"calls_sha256": sha, "n_calls": len(calls), "images_verified": len(seen), "p0_sha256": L.P0_SHA,
          "jobs_sha256": L.sha256_file(E5 / "jobs.csv")}
    (RUN / "calls/frozen.json").write_text(json.dumps(fr, indent=2) + "\n"); print(fr)


if __name__ == "__main__":
    main()
