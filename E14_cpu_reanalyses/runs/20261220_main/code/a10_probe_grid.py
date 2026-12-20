#!/usr/bin/env python3
"""E14 A10 -- extension of input_pipeline_audit/code/probe_inputs.py to the 17 grid conditions (processor only, CPU,
local processor files, no model call). The original file is not modified: its processor builders (`build`, `pix`) are
copied here unchanged for the five grid judges; the edge-strip test is not repeated (done on the baseline images by the
audit). For every image the judge saw in the E7 grid (image paths and sha256 taken from the frozen E7 call files),
the processed geometry is recorded, from which the effective glyph size at model input follows:
  Qwen2.5-VL / Qwen3-VL : image_grid_thw (t, h, w) x patch size -> resized height/width (aspect kept)
  Gemma4                : image_position_ids (cols, rows) x side of one pixel_values row (sqrt(dim/3) px)
  Gemma-3               : fixed 896 x 896 (x and y scale differ)
  InternVL3.5 (HF)      : tile grid (cols, rows) from the processor's own get_optimal_tiled_canvas (checked against the
                          number of tiles in pixel_values), tiles of 448 px, plus a 448 x 448 thumbnail when > 1 tile
usage: a10_probe_grid.py <model_key> [--limit N]   -> analysis/A10/probe/<model_key>.per_image.csv
Prints E14_A10_PROBE_OK <model_key> at the end."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
_HF_HOME = __import__("os").environ.get("HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")  # Hugging Face cache of the machine that runs this
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT + ""); PKG = EXP / "original_archive"
OUT = EXP / "E14_cpu_reanalyses/runs/20261220_main/analysis/A10/probe"
CALLS = EXP / "E7_rq2_fullgrid_gemma4/runs/20261217_main/calls"
# ---- copied unchanged from input_pipeline_audit/code/probe_inputs.py (five grid judges only)
M = {"qwen": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5", "qwen_legacy"),
     "qwen3": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "chat"),
     "gemma": ("google/gemma-3-12b-it", "96b6f1eccf38110c56df3a15bffe176da04bfd80", "chat"),
     "gemma4": ("google/gemma-4-12B-it", "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7", "chat"),
     "internvl3_5": ("OpenGVLab/InternVL3_5-8B-HF", "741a7d03020411e666c6109218ab71e08151ef86", "chat")}
BASES = [Path(_HF_HOME + ""), Path(_HF_HOME + "/hub"), Path.home() / ".cache/huggingface/hub", Path(_HF_HOME + "/hub")]
def snap(mid, rev):
    for b in BASES:
        p = b / ("models--" + mid.replace("/", "--")) / "snapshots" / rev
        if p.exists() and any((p / n).exists() for n in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")): return p
    return None
def build(key):
    mid, rev, fam = M[key]; s = snap(mid, rev)
    if s is None: raise FileNotFoundError(f"snapshot absent: {mid}@{rev}")
    from transformers import AutoProcessor
    if fam == "qwen_legacy":
        p = AutoProcessor.from_pretrained(str(s), trust_remote_code=True)
        def f(im):
            t = p.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image", "image": im}]}], tokenize=False, add_generation_prompt=True)
            return dict(p(text=[t], images=[im], return_tensors="pt"))
        return f, p.image_processor.to_dict()
    kw = {"local_files_only": True}
    p = AutoProcessor.from_pretrained(s, **kw)
    def f(im):
        k = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        if key == "gemma4": k["enable_thinking"] = False
        return dict(p.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image", "image": im}]}], **k))
    return f, p.image_processor.to_dict()
def pix(o):
    for k in ("pixel_values", "input_image_embeds"):
        if k in o: return k, o[k]
    raise KeyError(list(o))
# ---- end of copied part


def images():
    """(condition, rq0_id, relative path, sha256) of every image in the 17 frozen E7 call files."""
    seen = {}
    for name in [x.strip() for x in open(CALLS / "queue.txt") if x.strip()]:
        for line in open(CALLS / name):
            c = json.loads(line)
            parts = [x for x in c["content"] if x["type"] == "image"]
            for x, sid in zip(parts, (c["meta"]["snippet_first"], c["meta"]["snippet_second"])):
                k = (c["meta"]["condition"], sid)
                if k in seen:
                    assert seen[k] == (x["path"], x["sha256"])
                else:
                    seen[k] = (x["path"], x["sha256"])
    assert len(seen) == 17 * 552, len(seen)
    return [(k[0], k[1], v[0], v[1]) for k, v in sorted(seen.items())]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("key"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); key = a.key
    OUT.mkdir(parents=True, exist_ok=True)
    f, cfg = build(key)
    (OUT / f"{key}.image_processor_config.json").write_text(json.dumps(cfg, indent=1, default=str) + "\n")
    todo = images()
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)][: a.limit]
    rows, t0 = [], time.time()
    for n, (cnd, sid, rel, sha) in enumerate(todo):
        data = (PKG / rel).read_bytes(); assert hashlib.sha256(data).hexdigest() == sha, rel
        im = Image.open(PKG / rel).convert("RGB"); W, H = im.size
        o = f(im); name, pv = pix(o)
        r = dict(model=key, condition=cnd, rq0_id=sid, width=W, height=H, tensor_shape="x".join(map(str, pv.shape)))
        if key in ("qwen", "qwen3"):
            ps = int(cfg["patch_size"]); t, gh, gw = [int(v) for v in torch.as_tensor(o["image_grid_thw"]).reshape(-1)[:3]]
            r.update(proc_w=gw * ps, proc_h=gh * ps, patch_px=ps, visual_tokens=gh * gw // (int(cfg.get("merge_size", 2)) ** 2))
        elif key == "gemma4":
            side = int(round((pv.shape[-1] / 3) ** 0.5)); cols, rws = [int(v) for v in (torch.as_tensor(o["image_position_ids"]).reshape(-1, 2).max(0).values + 1)]
            assert side * side * 3 == pv.shape[-1]
            r.update(proc_w=cols * side, proc_h=rws * side, patch_px=int(cfg["patch_size"]), visual_tokens=cols * rws)
        elif key == "gemma":
            assert tuple(pv.shape[-2:]) == (896, 896)
            r.update(proc_w=896, proc_h=896, patch_px=14, visual_tokens=256)
        elif key == "internvl3_5":
            from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas
            cols, rws = get_optimal_tiled_canvas((H, W), (448, 448), int(cfg.get("min_patches", 1)), int(cfg.get("max_patches", 12)))
            tiles = cols * rws + (1 if cols * rws > 1 else 0)
            assert tiles == pv.shape[0], (rel, cols, rws, pv.shape)
            r.update(proc_w=cols * 448, proc_h=rws * 448, patch_px=14, visual_tokens=pv.shape[0] * 256, tiles=int(pv.shape[0]),
                     thumb_scale_y=448 / H, thumb_scale_x=448 / W)
        r["scale_x"] = r["proc_w"] / W; r["scale_y"] = r["proc_h"] / H
        rows.append(r)
        if n % 1000 == 0:
            print(f"{key} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{key}.per_image{'.test' if a.limit else ''}.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"{key}: {len(rows)} images, {time.time() - t0:.0f}s, median scale_y {np.median([r['scale_y'] for r in rows]):.3f}")
    print(f"E14_A10_PROBE_OK {key}" + (" (test)" if a.limit else ""))


if __name__ == "__main__":
    main()
