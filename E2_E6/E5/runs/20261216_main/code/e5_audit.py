#!/usr/bin/env python3
"""E5 identical-display audit.

  e5_audit.py files            -> audit/file_pixel_audit.csv   (file hash, decoded RGB size + pixels)
  e5_audit.py processor MODEL  -> audit/processor_audit_<MODEL>.csv (model's own image preprocessing)

Each of the 2,100 source x factor comparisons is classified.  No model inference.
"""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import csv, hashlib, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E5 = RUN.parents[1]
PKG = Path(_REPRO_ROOT + "/original_archive")
OUT = RUN / "audit"; OUT.mkdir(exist_ok=True)
jobs = [j for j in csv.DictReader(open(E5 / "jobs.csv")) if j["order"] == "AB"]
assert len(jobs) == 2100
inv = dict(reversed(l.split("  ", 1)) for l in (E5 / "inputs.sha256").read_text().splitlines())


def rgb(rel):
    with Image.open(PKG / rel) as im:
        return im.convert("RGB").copy()


def files():
    rows = []
    for j in jobs:
        a, b = rgb(j["first_path"]), rgb(j["second_path"])
        ha = hashlib.sha256((PKG / j["first_path"]).read_bytes()).hexdigest()
        hb = hashlib.sha256((PKG / j["second_path"]).read_bytes()).hexdigest()
        assert ha == inv[j["first_path"]] and hb == inv[j["second_path"]]
        same_size = a.size == b.size
        na, nb = np.asarray(a), np.asarray(b)
        same_pixels = same_size and bool((na == nb).all())
        rows.append({"source_id": j["source_id"], "language": j["language"], "factor": j["factor"],
                     "file_hash_equal": ha == hb, "jobs_same_file_hash": j["same_file_hash"],
                     "size_first": f"{a.size[0]}x{a.size[1]}", "size_second": f"{b.size[0]}x{b.size[1]}",
                     "rgb_size_equal": same_size, "rgb_pixels_equal": same_pixels,
                     "differing_pixel_share": (float((na != nb).any(axis=2).mean()) if same_size else "")})
    with open(OUT / "file_pixel_audit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import collections
    print(collections.Counter((r["factor"], r["file_hash_equal"], r["rgb_pixels_equal"]) for r in rows))
    assert all(str(r["file_hash_equal"]) == r["jobs_same_file_hash"] for r in rows)
    print("FILES_AUDIT_OK")


def processor(model):
    sys.path.insert(0, str(E5.parent / "common"))
    import core
    e1 = core.load_e1()
    from transformers import AutoProcessor
    cfg = e1.MODELS[model]
    snap = e1.snapshot_path(cfg["id"], cfg["revision"])
    proc = (AutoProcessor.from_pretrained(str(snap), trust_remote_code=True) if model == "qwen"
            else AutoProcessor.from_pretrained(snap, local_files_only=True))
    ip = proc.image_processor

    def feat(img):
        out = ip(images=[img], return_tensors="np")
        return {k: np.asarray(v) for k, v in out.items()}

    rows = []
    for n, j in enumerate(jobs):
        fa, fb = feat(rgb(j["first_path"])), feat(rgb(j["second_path"]))
        same_shape = all(fa[k].shape == fb[k].shape for k in fa)
        same = same_shape and all(bool((fa[k] == fb[k]).all()) for k in fa)
        pv = next(k for k in fa if "pixel" in k)
        rows.append({"source_id": j["source_id"], "factor": j["factor"], "model": model,
                     "processor_keys": "|".join(sorted(fa)), "shape_first": str(fa[pv].shape),
                     "shape_second": str(fb[pv].shape), "processor_output_equal": same,
                     "max_abs_diff": (float(np.abs(fa[pv].astype(np.float64) - fb[pv]).max())
                                      if same_shape else "")})
        if n % 300 == 0:
            print(n, flush=True)
    with open(OUT / f"processor_audit_{model}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    import collections
    print(collections.Counter((r["factor"], r["processor_output_equal"]) for r in rows))
    print(f"PROCESSOR_AUDIT_OK {model} image_processor={type(ip).__name__}")


if __name__ == "__main__":
    files() if sys.argv[1] == "files" else processor(sys.argv[2])
