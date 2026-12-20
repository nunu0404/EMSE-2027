#!/usr/bin/env python3
"""Gemma4: is an image pre-processed identically alone, as first and as second image of a pair? (processor only, CPU)"""
_HF_HOME = __import__("os").environ.get("HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")  # Hugging Face cache of the machine that runs this
import json, hashlib, sys
from pathlib import Path
import torch
from transformers import AutoProcessor
from PIL import Image
RUN = Path(__file__).resolve().parents[1]; PKG = RUN.parents[2] / "original_archive"
SNAP = _HF_HOME + "/hub/models--google--gemma-4-12B-it/snapshots/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7"
proc = AutoProcessor.from_pretrained(SNAP)
calls = [json.loads(l) for l in open(RUN / "calls/pilot_gemma4.jsonl")]
def pv(images, texts):
    content = []
    for t, im in zip(texts, images): content += [{"type": "text", "text": t}, {"type": "image", "image": im}]
    out = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", enable_thinking=False)
    x = out["pixel_values"]; n = int((out["input_ids"] == proc.tokenizer.convert_tokens_to_ids("<|image|>")).sum())
    return x, n, {k: list(v.shape) for k, v in out.items() if hasattr(v, "shape")}
rows = []
imgs = [(c["call_id"], Image.open(PKG / c["content"][1]["path"]).convert("RGB")) for c in calls]
for k, (cid, im) in enumerate(imgs):
    other = imgs[(k + 7) % len(imgs)][1]
    s, ns, shp = pv([im], ["x"]); a, na, shp2 = pv([im, other], ["x", "y"]); b, nb, _ = pv([other, im], ["x", "y"])
    def part(x, i):
        return x[i] if x.shape[0] == 2 else None
    rows.append({"call_id": cid, "size": im.size, "single_shape": shp.get("pixel_values"), "pair_shape": shp2.get("pixel_values"), "single_image_tokens": ns, "pair_image_tokens": na,
                 "same_as_first": bool(part(a, 0) is not None and part(a, 0).shape == s[0].shape and torch.equal(part(a, 0), s[0])),
                 "same_as_second": bool(part(b, 1) is not None and part(b, 1).shape == s[0].shape and torch.equal(part(b, 1), s[0]))})
res = {"n": len(rows), "same_as_first": sum(r["same_as_first"] for r in rows), "same_as_second": sum(r["same_as_second"] for r in rows), "rows": rows}
(RUN / "audit/gemma4_single_vs_pair_preprocessing.json").write_text(json.dumps(res, indent=1) + "\n"); print({k: v for k, v in res.items() if k != "rows"}); print(rows[0]); print(rows[1])
