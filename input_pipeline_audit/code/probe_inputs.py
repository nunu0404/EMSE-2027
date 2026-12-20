#!/usr/bin/env python3
"""Audit of what each judging pipeline actually feeds the model for one code image (processor only, CPU, no model call).
For every baseline RQ2 image (552) and every model pipeline used in the paper or in the new experiments:
  - shape of the pixel tensor, number of image patches/tokens where available;
  - for each of the four image edges: does changing a 6 % strip at that edge change the processor output?
    (no change = that part of the image never reaches the model, i.e. it is cropped away).
The processors are loaded and called as the archived adapters do (default arguments).
usage: probe_inputs.py <model_key> ..."""
_HF_HOME = __import__("os").environ.get("HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")  # Hugging Face cache of the machine that runs this
import csv, json, sys, traceback
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
OUT = Path(__file__).resolve().parents[1] / "out"; EXP = OUT.parents[1]; PKG = EXP / "original_archive"
M = {"qwen": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5", "qwen_legacy"),
     "qwen3": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "chat"),
     "gemma": ("google/gemma-3-12b-it", "96b6f1eccf38110c56df3a15bffe176da04bfd80", "chat"),
     "gemma4": ("google/gemma-4-12B-it", "707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7", "chat"),
     "internvl3_5": ("OpenGVLab/InternVL3_5-8B-HF", "741a7d03020411e666c6109218ab71e08151ef86", "chat"),
     "internvl3": ("OpenGVLab/InternVL3-8B", "853e3a797a661694b1b8ece0cb72dc2b23e3dac9", "internvl_legacy"),
     "ministral": ("mistralai/Ministral-3-8B-Instruct-2512-BF16", "f6fae9795746f63c9be8344932f01275f3c63734", "chat"),
     "phi": ("microsoft/Phi-4-multimodal-instruct", "93f923e1a7727d1c4f446756212d9d3e8fcc5d81", "phi")}
BASES = [Path(_HF_HOME + ""), Path(_HF_HOME + "/hub"), Path.home() / ".cache/huggingface/hub", Path(_HF_HOME + "/hub")]
def snap(mid, rev):
    for b in BASES:
        p = b / ("models--" + mid.replace("/", "--")) / "snapshots" / rev
        if p.exists() and any((p / n).exists() for n in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json")): return p
    return None
def build(key):
    mid, rev, fam = M[key]; s = snap(mid, rev)
    if s is None: raise FileNotFoundError(f"snapshot absent: {mid}@{rev}")
    from transformers import AutoProcessor, AutoImageProcessor
    if fam == "internvl_legacy":
        ip = AutoImageProcessor.from_pretrained(s, trust_remote_code=True); return lambda im: dict(ip(images=[im], return_tensors="pt")), ip.to_dict()
    if fam == "qwen_legacy":
        p = AutoProcessor.from_pretrained(str(s), trust_remote_code=True)
        def f(im):
            t = p.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image", "image": im}]}], tokenize=False, add_generation_prompt=True)
            return dict(p(text=[t], images=[im], return_tensors="pt"))
        return f, p.image_processor.to_dict()
    if fam == "phi":
        p = AutoProcessor.from_pretrained(s, local_files_only=True, trust_remote_code=True, use_fast=False)
        return (lambda im: dict(p(text="<|user|><|image_1|>x<|end|><|assistant|>", images=[im], return_tensors="pt"))), p.image_processor.to_dict()
    kw = {"local_files_only": True}
    if key == "ministral": kw["fix_mistral_regex"] = True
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
def strip(im, edge, frac=0.06):
    w, h = im.size; box = {"left": (0, 0, int(w * frac), h), "right": (w - int(w * frac), 0, w, h), "top": (0, 0, w, int(h * frac)), "bottom": (0, h - int(h * frac), w, h)}[edge]
    out = im.copy(); out.paste(ImageOps.invert(im.crop(box)), box[:2]); return out
meta = [r for r in csv.DictReader(open(PKG / "data/render_metadata/perturbation_render_metadata.csv")) if r["condition"] == "baseline"]
for key in sys.argv[1:]:
    try:
        f, cfg = build(key)
    except Exception as e:
        (OUT / f"{key}.FAILED.txt").write_text(traceback.format_exc()); print("FAILED", key, repr(e)[:200], flush=True); continue
    (OUT / f"{key}.image_processor_config.json").write_text(json.dumps(cfg, indent=1, default=str) + "\n")
    rows = []
    for r in meta:
        im = Image.open(PKG / f"images/rq2_perturbation/baseline/{r['rq0_id']}.png").convert("RGB")
        o = f(im); name, pv = pix(o); row = {"model": key, "rq0_id": r["rq0_id"], "language": r["language"], "width": im.width, "height": im.height,
                                              "tensor": name, "tensor_shape": "x".join(map(str, pv.shape))}
        for extra in ("image_grid_thw", "num_patches", "num_crops", "image_sizes", "num_soft_tokens_per_image", "image_position_ids", "num_img_tokens"):
            if extra in o:
                v = o[extra]; row[extra] = (json.dumps(torch.as_tensor(v).reshape(-1)[:6].tolist()) if extra != "image_position_ids" else json.dumps((torch.as_tensor(v).reshape(-1, 2).max(0).values + 1).tolist()))
        for edge in ("left", "right", "top", "bottom"):
            _, q = pix(f(strip(im, edge))); row[f"sees_{edge}_edge"] = bool(q.shape != pv.shape or not torch.equal(q, pv))
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(OUT / f"{key}.per_image.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys); w.writeheader(); w.writerows(rows)
    n = len(rows); print("DONE", key, n, "shapes", len({r["tensor_shape"] for r in rows}), {e: sum(r[f"sees_{e}_edge"] for r in rows) for e in ("left", "right", "top", "bottom")}, "example", rows[0]["tensor_shape"], flush=True)
print("PROBE_END")
