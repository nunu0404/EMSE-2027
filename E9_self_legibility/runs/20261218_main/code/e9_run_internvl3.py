#!/usr/bin/env python3
"""E9 transcription runner for InternVL3-8B, through the archived RQ2 code path:
DirectInternVLJudge (experiments/rq0_viability/scripts/run_judge_pairs.py) = AutoImageProcessor (one 448x448 tile per
image, no dynamic tiling), model.chat, BF16, greedy. A single image is presented as the archived class presents it:
prompt + "\\n\\nImage-1: <image>".  --gate N re-runs N archived pair calls first (same adapter as July) and stores the
comparison; it also checks that an image is pre-processed identically alone, as first and as second image of a pair.
Resumable by call_id; a failed call is retried once, then logged in errors.jsonl and left missing."""
_HF_HOME = __import__("os").environ.get("HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")  # Hugging Face cache of the machine that runs this
import argparse, hashlib, importlib.util, json, os, platform, sys, time
from datetime import datetime, timezone
from pathlib import Path
RUN = Path(__file__).resolve().parents[1]; EXP = RUN.parents[2]; PKG = EXP / "original_archive"
REV = "853e3a797a661694b1b8ece0cb72dc2b23e3dac9"
SNAP = Path(_HF_HOME + f"/hub/models--OpenGVLab--InternVL3-8B/snapshots/{REV}")
PILOT = EXP / "results/protocol_unified_3lang_20260720/code/run_logit_pilot.py"
ARCH = PKG / "results/rq2_reliability/raw_inference/perturbation/raw/OpenGVLab__InternVL3-8B__image_only__promptB__seed42__full_20260721.jsonl"
now = lambda: datetime.now(timezone.utc).isoformat()
sha = lambda b: hashlib.sha256(b).hexdigest()
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gate", type=int, default=0); a = ap.parse_args()
    import torch, transformers
    from PIL import Image
    a.out.mkdir(parents=True, exist_ok=True)
    raw_path = a.out / f"internvl3__{a.jobs.stem}.jsonl"; err_path = a.out / f"internvl3__{a.jobs.stem}.errors.jsonl"
    jobs = [json.loads(l) for l in open(a.jobs)]
    done = {json.loads(l)["call_id"] for l in open(raw_path)} if raw_path.exists() else set()
    todo = [j for j in jobs if j["call_id"] not in done]
    print(f"E9 internvl3 jobs={len(jobs)} done={len(done)} todo={len(todo)}", flush=True)
    pilot = load("grounded_logit_capture", PILOT); runner = pilot.load_runner()
    torch.manual_seed(42); t0 = time.time()
    judge = None
    for _ in range(4):   # transformers copies only part of the repository's .py files into its module cache: add the missing ones
        try:
            judge = runner.DirectInternVLJudge(str(SNAP), "bf16", 24, 0.0, 1.0); break
        except FileNotFoundError as e:
            import shutil
            miss = Path(e.filename); src = SNAP / miss.name
            if miss.suffix != ".py" or not src.exists(): raise
            shutil.copy(src, miss); print(f"module cache: added {miss.name} (sha256 {sha(src.read_bytes())[:12]})", flush=True)
    assert judge is not None
    load_s = time.time() - t0; tok = judge.tokenizer
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    def rgb(rel, expected=None):
        b = (PKG / rel).read_bytes()
        if expected: assert sha(b) == expected, rel
        with Image.open(PKG / rel) as im: return im.convert("RGB").copy()
    def tiles(images):
        return judge.image_processor(images=images, return_tensors="pt")["pixel_values"]
    session = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
    man_path = a.out / f"internvl3__{a.jobs.stem}.manifest.json"
    man = json.load(open(man_path)) if man_path.exists() else {"model_key": "internvl3", "jobs_file": str(a.jobs), "jobs_sha256": sha(a.jobs.read_bytes()), "sessions": []}
    assert man["jobs_sha256"] == sha(a.jobs.read_bytes()), "jobs file changed"
    ses = {"session_id": session, "started_at_utc": now(), "status": "running", "calls_at_start": len(done), "model_load_s": round(load_s, 2),
           "model_id": "OpenGVLab/InternVL3-8B", "model_revision": REV, "model_snapshot": str(SNAP),
           "adapter": "DirectInternVLJudge (archived RQ2 path): AutoImageProcessor, one tile per image, model.chat",
           "image_processor": judge.image_processor.to_dict() if hasattr(judge.image_processor, "to_dict") else str(judge.image_processor),
           "question_format": "<prompt>\\n\\nImage-1: <image>", "generation": {"dtype": "bfloat16", "do_sample": False, "batch_size": 1, "seed": 42},
           "code_sha256": {"e9_run_internvl3.py": sha(Path(__file__).read_bytes()), "run_logit_pilot.py": sha(PILOT.read_bytes()),
                           "run_judge_pairs.py": sha(Path(runner.__file__).read_bytes())},
           "environment": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                           "cuda_device_name": torch.cuda.get_device_name(0), "cuda_total_memory_mib": torch.cuda.get_device_properties(0).total_memory // 2**20,
                           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "hostname": platform.node()}}
    man["sessions"].append(ses)
    def save(): man_path.write_text(json.dumps(man, indent=2, default=str) + "\n")
    save()
    # ---------------------------------------------------------------- gate: archived pair calls, archived adapter
    if a.gate:
        import csv
        p0 = open(PKG / "config/prompts/prompt_B_readability_judge.txt").read() if (PKG / "config/prompts/prompt_B_readability_judge.txt").exists() else None
        assert p0 and sha(p0.encode()) == "1eb486ba7a7f1908b4279446aec106117fd209d410f7309ca2c5a64bcb978ae1"
        want = {}; per = a.gate // 12
        for line in open(ARCH):
            r = json.loads(line)
            if r["condition"] in ("baseline", "gaussian_sigma_4"):
                k = (r["condition"], r["language"])
                pairs = want.setdefault(k, {})
                if r["pair_id"] in pairs or len(pairs) < per: pairs.setdefault(r["pair_id"], []).append(r)
        rows = []
        for (cond, lang), pairs in want.items():
            for pid, calls in pairs.items():
                for r in calls:
                    ia = rgb(f"images/rq2_perturbation/{cond}/{r['snippet_first']}.png"); ib = rgb(f"images/rq2_perturbation/{cond}/{r['snippet_second']}.png")
                    pair_t = tiles([ia, ib]); same = bool(torch.equal(pair_t[0], tiles([ia])[0]) and torch.equal(pair_t[1], tiles([ib])[0]))
                    _, info = pilot.internvl_generate(judge, p0.replace("{language}", lang), ia, ib)
                    rows.append({"condition": cond, "language": lang, "pair_id": pid, "order": r["order"], "archived_choice": r["parsed_choice"],
                                 "new_choice": info.get("parsed_choice"), "archived_raw": r["raw_output"], "new_raw": info["raw_output"],
                                 "archived_margin": r["margin"], "new_margin": info.get("margin"), "single_equals_pair_preprocessing": same})
        n = len(rows); res = {"calls": n, "same_choice": sum(r["archived_choice"] == r["new_choice"] for r in rows),
                              "same_raw_output": sum(r["archived_raw"] == r["new_raw"] for r in rows),
                              "max_abs_margin_diff": max(abs((r["archived_margin"] or 0) - (r["new_margin"] or 0)) for r in rows),
                              "single_equals_pair_preprocessing": sum(r["single_equals_pair_preprocessing"] for r in rows), "rows": rows}
        (a.out / "internvl3_gate_vs_archive.json").write_text(json.dumps(res, indent=1) + "\n")
        print("GATE", {k: v for k, v in res.items() if k != "rows"}, flush=True)
    # ---------------------------------------------------------------- transcription
    orig_generate = judge.model.generate; cap = {}
    def capture(*args, **kw):
        cap["input_tokens"] = int(kw["input_ids"].shape[1]) if "input_ids" in kw else None
        out = orig_generate(*args, **kw); cap["ids"] = out[0].tolist(); return out
    def one(j):
        img = rgb(j["path"], j["sha256"]); pv = tiles([img])
        pix_sha = sha(pv.to(torch.float32).contiguous().numpy().tobytes())
        question = j["prompt"] + "\n\nImage-1: <image>"
        judge.model.generate = capture
        try:
            torch.cuda.synchronize(); t = time.perf_counter()
            with torch.no_grad():
                resp = judge.model.chat(tok, pv.to(judge.device, dtype=judge.torch_dtype), question,
                                        {"max_new_tokens": j["max_new_tokens"], "do_sample": False},
                                        num_patches_list=[1], history=None, return_history=False)
            torch.cuda.synchronize(); lat = time.perf_counter() - t
        finally:
            judge.model.generate = orig_generate
        ids = cap["ids"]; ended = bool(ids) and ids[-1] in eos_ids
        return {"raw_output": tok.decode(ids, skip_special_tokens=True), "chat_response_stripped": str(resp),
                "gen_tokens": len(ids), "ended_with_eos": ended, "reached_max_new_tokens": len(ids) >= j["max_new_tokens"],
                "finish_reason": "eos" if ended else ("length" if len(ids) >= j["max_new_tokens"] else "other"),
                "input_tokens": cap.get("input_tokens"), "pixel_values_sha256": pix_sha, "pixel_values_shape": list(pv.shape),
                "image_sha256": [j["sha256"]], "latency_s": round(lat, 4)}
    torch.cuda.reset_peak_memory_stats(); start = time.monotonic(); written = 0
    with open(raw_path, "a") as h:
        for j in todo:
            info, attempts = None, 0
            for attempts in (1, 2):
                try: info = one(j); break
                except Exception as e:  # noqa
                    with open(err_path, "a") as eh: eh.write(json.dumps({"call_id": j["call_id"], "attempt": attempts, "error": repr(e)[:500], "at": now()}) + "\n")
                    torch.cuda.empty_cache()
            if info is None: continue
            row = {"call_id": j["call_id"], "model_key": "internvl3", **{k: j[k] for k in ("experiment", "rq0_id", "language", "sigma_px", "condition", "image_width", "image_height")},
                   **info, "max_new_tokens": j["max_new_tokens"], "attempts": attempts, "session_id": session, "created_at_utc": now()}
            h.write(json.dumps(row, ensure_ascii=True) + "\n"); h.flush(); written += 1
            if written % 50 == 0:
                el = time.monotonic() - start; print(f"PROGRESS internvl3 {len(done) + written}/{len(jobs)} rate={written / el:.3f}/s eta_min={(len(todo) - written) / (written / el) / 60:.1f}", flush=True)
    total = len(done) + written
    ses.update({"status": "complete" if total == len(jobs) else "incomplete", "calls_written": written, "elapsed_s": round(time.monotonic() - start, 1),
                "peak_memory_mib": torch.cuda.max_memory_allocated() // 2**20, "finished_at_utc": now()}); save()
    print(f"RUN_DONE internvl3 total={total}/{len(jobs)} elapsed_s={ses['elapsed_s']}" if total == len(jobs) else f"RUN_INCOMPLETE {total}/{len(jobs)}", flush=True)
if __name__ == "__main__":
    main()
