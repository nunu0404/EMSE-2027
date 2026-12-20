#!/usr/bin/env python3
"""E5 optional extension: Gemma4 on the six archived RQ3 contrasts (1,800 contrasts x 2 orders = 3,600 calls).
Calls use the original image layout and the unmodified P0.  Inputs come from the public package and every
image is verified against the sha256 recorded in data/rq3_variants/rq3_render_metadata.csv."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import csv, hashlib, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2] / "common"))
import prep_lib as L
PKG = Path(_REPRO_ROOT + "/original_archive")


def main():
    p0 = L.p0_template()
    meta = {(r["base_id"], r["variant"]): r for r in csv.DictReader(open(PKG / "data/rq3_variants/rq3_render_metadata.csv"))}
    con = list(csv.DictReader(open(PKG / "data/rq3_variants/rq3_contrast_manifest.csv")))
    assert len(con) == 1800 and len(meta) == 1200
    checked, calls = {}, []
    for c in con:
        for order, (f, s) in (("AB", (c["variant_i"], c["variant_j"])), ("BA", (c["variant_j"], c["variant_i"]))):
            content = [{"type": "text", "text": p0.format(language=c["language"])}]
            for label, v in (("A", f), ("B", s)):
                rel = f"images/rq3_variants/{v}/{c['base_id']}.png"
                if rel not in checked:
                    h = hashlib.sha256((PKG / rel).read_bytes()).hexdigest()
                    assert h == meta[(c["base_id"], v)]["image_sha256"], rel
                    checked[rel] = h
                content += [{"type": "text", "text": f"Code {label} image:"},
                            {"type": "image", "path": rel, "sha256": checked[rel]}]
            calls.append({"call_id": f"{c['contrast_id']}|{order}",
                          "meta": {"experiment": "E5_historical", "contrast_id": c["contrast_id"], "base_id": c["base_id"],
                                   "source_id": c["rq0_id"], "language": c["language"], "order": order,
                                   "first_variant": f, "second_variant": s},   # contrast type / target are NOT in the call
                          "content": content})
    sha = L.write_jsonl(RUN / "calls/e5h_calls.jsonl", calls)
    frozen = {"calls_sha256": sha, "n_calls": len(calls), "images_verified": len(checked), "p0_sha256": L.P0_SHA,
              "contrast_manifest_sha256": L.sha256_file(PKG / "data/rq3_variants/rq3_contrast_manifest.csv"),
              "render_metadata_sha256": L.sha256_file(PKG / "data/rq3_variants/rq3_render_metadata.csv")}
    (RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n"); print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
