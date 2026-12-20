#!/usr/bin/env python3
"""E9 extension (InternVL3.5-8B): build the transcription calls in the format of the shared runner
E2_E6/common/run_calls.py, which also produced InternVL3.5's verdicts in the E7 five-model grid.
Same 552 snippets x 4 screens, prompt, images and generation limit (2,048) as the E9 main run; pilot = the same
15 snippets x 4 screens as the E9 main pilot. Reads only ids, language and image metadata (no source, no rating)."""
import csv, hashlib, json, random
from pathlib import Path
from PIL import Image
RUN = Path(__file__).resolve().parents[1]; E9 = RUN.parents[1]; PKG = E9.parent / "original_archive"
PROMPT = ("Transcribe the code exactly as displayed. Preserve case, punctuation, indentation and line breaks. "
          "Omit the line-number gutter. Return only code, without Markdown or explanations.")
MAX_NEW = 2048
COND = {"0": "baseline", "1": "gaussian_sigma_1", "2": "gaussian_sigma_2", "4": "gaussian_sigma_4"}
main_frozen = json.load(open(E9 / "runs/20261218_main/calls/main_frozen.json"))
assert main_frozen["prompt"] == PROMPT and main_frozen["max_new_tokens"] == MAX_NEW
meta = {(r["condition"], r["rq0_id"]): r for r in csv.DictReader(open(PKG / "data/render_metadata/perturbation_render_metadata.csv"))}
jobs = [j for j in csv.DictReader(open(E9 / "inputs/jobs.csv")) if j["model"] == "InternVL3-8B"]   # same 2,208 (snippet, sigma) units
assert len(jobs) == 2208
ids = sorted({j["rq0_id"] for j in jobs}); lang = {i: meta[("baseline", i)]["language"] for i in ids}
rng = random.Random(20261218)   # identical draw to the E9 main pilot
pilot_ids = {i for l in ("java", "python", "cuda") for i in rng.sample([x for x in ids if lang[x] == l], 5)}
main_pilot = {json.loads(x)["meta"]["rq0_id"] for x in open(E9 / "runs/20261218_main/calls/pilot_gemma4.jsonl")}
assert pilot_ids == main_pilot
checked = {}
def image(cond, sid):
    rel = f"images/rq2_perturbation/{cond}/{sid}.png"
    if rel not in checked:
        h = hashlib.sha256((PKG / rel).read_bytes()).hexdigest(); m = meta[(cond, sid)]
        assert h == m["image_sha256"], rel
        with Image.open(PKG / rel) as im:
            assert (im.width, im.height) == (int(m["image_width"]), int(m["image_height"])), rel
            checked[rel] = {"path": rel, "sha256": h, "width": im.width, "height": im.height}
    return checked[rel]
def call(j):
    cond = COND[j["sigma_px"]]; im = image(cond, j["rq0_id"])
    m = {"experiment": "E9x", "rq0_id": j["rq0_id"], "language": lang[j["rq0_id"]], "sigma_px": int(j["sigma_px"]), "condition": cond,
         "image_width": im["width"], "image_height": im["height"]}
    return {"call_id": f'{j["rq0_id"]}|{j["sigma_px"]}', "meta": m, "extract": False, "max_new_tokens": MAX_NEW,
            "content": [{"type": "text", "text": PROMPT}, {"type": "image", "path": im["path"], "sha256": im["sha256"]}]}
frozen = {"prompt": PROMPT, "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(), "max_new_tokens": MAX_NEW, "files": {}}
for name, rows in (("pilot_internvl3_5.jsonl", [call(j) for j in jobs if j["rq0_id"] in pilot_ids]), ("main_internvl3_5.jsonl", [call(j) for j in jobs])):
    p = RUN / "calls" / name
    assert not p.exists(), f"{p} exists: frozen files are not rewritten"
    p.write_text("".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows))
    frozen["files"][name] = {"rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
frozen["images_verified"] = len(checked)
(RUN / "calls/frozen.json").write_text(json.dumps(frozen, indent=2) + "\n"); print(json.dumps(frozen, indent=2))
