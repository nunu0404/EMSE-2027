#!/usr/bin/env python3
"""InternVL3.5-8B (HF processor, as in the shared runner): is an image pre-processed identically alone, as first and as
second image of a pair? Processor only, CPU, on the 60 pilot images. Writes audit/internvl3_5_single_vs_pair_preprocessing.json"""
_HF_HOME = __import__("os").environ.get("HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")  # Hugging Face cache of the machine that runs this
import json
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor
RUN = Path(__file__).resolve().parents[1]; PKG = RUN.parents[2] / "original_archive"
SNAP = _HF_HOME + "/hub/models--OpenGVLab--InternVL3_5-8B-HF/snapshots/741a7d03020411e666c6109218ab71e08151ef86"
proc = AutoProcessor.from_pretrained(SNAP)
calls = [json.loads(l) for l in open(RUN / "calls/pilot_internvl3_5.jsonl")]
def pv(images, texts):
    content = []
    for t, im in zip(texts, images):
        content += [{"type": "text", "text": t}, {"type": "image", "image": im}]
    out = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                                   return_dict=True, return_tensors="pt")
    return out["pixel_values"], out["input_ids"]
imgs = [(c["call_id"], Image.open(PKG / c["content"][1]["path"]).convert("RGB")) for c in calls]
rows = []
for k, (cid, im) in enumerate(imgs):
    other = imgs[(k + 7) % len(imgs)][1]
    s, _ = pv([im], ["x"]); a, _ = pv([im, other], ["x", "y"]); b, _ = pv([other, im], ["x", "y"]); n = s.shape[0]
    rows.append({"call_id": cid, "size": im.size, "single_patches": n, "pair_patches": int(a.shape[0]),
                 "same_as_first": bool(a.shape[0] >= n and torch.equal(a[:n], s)),
                 "same_as_second": bool(b.shape[0] >= n and torch.equal(b[-n:], s))})
res = {"n": len(rows), "same_as_first": sum(r["same_as_first"] for r in rows), "same_as_second": sum(r["same_as_second"] for r in rows),
       "patches_min_max": [min(r["single_patches"] for r in rows), max(r["single_patches"] for r in rows)], "rows": rows}
(RUN / "audit/internvl3_5_single_vs_pair_preprocessing.json").write_text(json.dumps(res, indent=1) + "\n")
print({k: v for k, v in res.items() if k != "rows"}); print(rows[0])
