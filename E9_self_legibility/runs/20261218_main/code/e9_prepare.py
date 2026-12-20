#!/usr/bin/env python3
"""E9 preparation. Builds the transcription job lists from inputs/jobs.csv and verifies every image against the
sha256 stored in the package render metadata. Reads only ids, language and image metadata: no source text, no rating.
usage: e9_prepare.py <tag> <max_new_tokens> [--pilot]"""
import csv, hashlib, json, random, sys
from pathlib import Path
from PIL import Image
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; PKG = EXP / "original_archive"
PROMPT = ("Transcribe the code exactly as displayed. Preserve case, punctuation, indentation and line breaks. "
          "Omit the line-number gutter. Return only code, without Markdown or explanations.")
COND = {"0": "baseline", "1": "gaussian_sigma_1", "2": "gaussian_sigma_2", "4": "gaussian_sigma_4"}
tag, max_new = sys.argv[1], int(sys.argv[2]); pilot = "--pilot" in sys.argv
meta = {(r["condition"], r["rq0_id"]): r for r in csv.DictReader(open(PKG / "data/render_metadata/perturbation_render_metadata.csv"))}
jobs = list(csv.DictReader(open(RUN.parents[1] / "inputs/jobs.csv")))
assert len(jobs) == 4416 and len({(j["model"], j["rq0_id"], j["sigma_px"]) for j in jobs}) == 4416
ids = sorted({j["rq0_id"] for j in jobs}); lang = {i: meta[("baseline", i)]["language"] for i in ids}
keep = set(ids)
if pilot:   # 3 languages x 5 ids, each on all four screens = 60 per model
    rng = random.Random(20261218)
    keep = {i for l in ("java", "python", "cuda") for i in rng.sample([x for x in ids if lang[x] == l], 5)}
checked = {}
def image(cond, sid):
    rel = f"images/rq2_perturbation/{cond}/{sid}.png"
    if rel not in checked:
        b = (PKG / rel).read_bytes(); h = hashlib.sha256(b).hexdigest(); m = meta[(cond, sid)]
        assert h == m["image_sha256"], rel
        with Image.open(PKG / rel) as im:
            assert (im.width, im.height) == (int(m["image_width"]), int(m["image_height"])), rel
            checked[rel] = {"path": rel, "sha256": h, "width": im.width, "height": im.height, "mode": im.mode}
    return checked[rel]
out = {"InternVL3-8B": [], "Gemma4-12B": []}
for j in jobs:
    if j["rq0_id"] not in keep: continue
    cond = COND[j["sigma_px"]]; im = image(cond, j["rq0_id"]); cid = f'{j["rq0_id"]}|{j["sigma_px"]}'
    m = {"experiment": "E9", "rq0_id": j["rq0_id"], "language": lang[j["rq0_id"]], "sigma_px": int(j["sigma_px"]), "condition": cond,
         "image_width": im["width"], "image_height": im["height"]}
    if j["model"] == "Gemma4-12B":   # format of E2_E6/common/run_calls.py
        out[j["model"]].append({"call_id": cid, "meta": m, "extract": False, "max_new_tokens": max_new,
                                "content": [{"type": "text", "text": PROMPT}, {"type": "image", "path": im["path"], "sha256": im["sha256"]}]})
    else:
        out[j["model"]].append({"call_id": cid, **m, "max_new_tokens": max_new, "prompt": PROMPT, "path": im["path"], "sha256": im["sha256"]})
frozen = {"tag": tag, "pilot": pilot, "max_new_tokens": max_new, "prompt": PROMPT, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
          "images_verified": len(checked), "ids": len(keep), "files": {}}
for model, name in (("InternVL3-8B", "internvl3"), ("Gemma4-12B", "gemma4")):
    p = RUN / "calls" / f"{tag}_{name}.jsonl"
    assert not p.exists(), f"{p} exists: frozen files are not rewritten"
    p.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in out[model]))
    frozen["files"][p.name] = {"rows": len(out[model]), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
(RUN / "calls" / f"{tag}_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n"); print(json.dumps(frozen, indent=2))
