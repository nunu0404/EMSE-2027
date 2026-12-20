#!/usr/bin/env python3
"""Post-hoc audit for Qwen2.5 (and any model given): rebuild the exact input ids of every image call on CPU,
confirm they hash to the ids recorded at inference time, and locate both label texts relative to the image-token
runs.  Needed because the run-time token search missed the first label when it is glued to the prompt
(".Code" is one token)."""
import bisect, csv, hashlib, json, re, sys
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUN.parents[2] / "common"))
import core
model = sys.argv[1] if len(sys.argv) > 1 else "qwen"
e1 = core.load_e1()
from transformers import AutoProcessor
cfg = e1.MODELS[model]
proc = AutoProcessor.from_pretrained(e1.snapshot_path(cfg["id"], cfg["revision"]))
tok = proc.tokenizer
rec = {}
for l in open(RUN / f"raw/{model}__e2_calls.jsonl"):
    r = json.loads(l); rec[r["call_id"]] = r
LAB = re.compile(r"Code ([AB]) image:")
img_ids = None
rows, bad_hash, bad_order, n = [], 0, 0, 0
for l in open(RUN / "calls/e2_calls.jsonl"):
    c = json.loads(l)
    if c["meta"]["route"] != "image":
        continue
    content, images = [], []
    for b in c["content"]:
        if b["type"] == "image":
            im = core.open_image(b["path"], b["sha256"]); images.append(im)
            content.append({"type": "image"} if cfg["family"] == "july_qwen" else {"type": "image", "image": im})
        else:
            content.append(b)
    if cfg["family"] == "july_qwen":
        text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        ids = proc(text=[text], images=images, return_tensors="pt")["input_ids"][0].tolist()
    else:      # same call as common/core.py for the other families
        ids = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                                       return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
    h = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    r = rec[c["call_id"]]
    same = h == r["input_ids_sha256"]
    bad_hash += not same
    pieces = [tok.decode([i], skip_special_tokens=False) for i in ids]
    off, s = [], 0
    for p in pieces:
        off.append(s); s += len(p)
    joined = "".join(pieces)
    labs = [(m.group(1), bisect.bisect_right(off, m.start()) - 1) for m in LAB.finditer(joined)]
    runs = r["image_token_runs"]
    ok = (len(labs) == 2 and len(runs) == 2 and "".join(x[0] for x in labs) == c["meta"]["first_label"] + c["meta"]["second_label"]
          and labs[0][1] < runs[0][0] and runs[0][0] + runs[0][1] <= labs[1][1] < runs[1][0])
    gap1 = runs[0][0] - labs[0][1] if len(labs) == 2 else None
    gap2 = runs[1][0] - labs[1][1] if len(labs) == 2 else None
    bad_order += not ok; n += 1
    rows.append([c["call_id"], same, ok, gap1, gap2])
out = RUN / f"audit/label_position_audit_{model}.csv"
out.parent.mkdir(exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["call_id", "input_ids_hash_equal", "label_text_before_its_image", "tokens_label1_start_to_image1", "tokens_label2_start_to_image2"]); w.writerows(rows)
import collections
print(f"LABEL_AUDIT model={model} image_calls={n} input_hash_mismatch={bad_hash} label_not_before_image={bad_order} "
      f"gap1={dict(collections.Counter(r[3] for r in rows))} gap2={dict(collections.Counter(r[4] for r in rows))}")
