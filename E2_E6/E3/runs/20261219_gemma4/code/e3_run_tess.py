#!/usr/bin/env python3
"""E3 runner: direct image judging vs. transcribe-then-judge, quality and cost (Gemma4-12B; copy of the Qwen2.5-VL-7B runner
of run 20261216_main with the judge model as the only change).

One process, one GPU.  Routes: image, source, rapid, easy, easy_pre, self.
For every repeat the route order is shuffled; inside a route the 900 pairs are processed
in file order, each pair = both orders (AB, BA) as independent conversations.
Transcripts are created once per unique image inside a (repeat, route) and reused only
there (cache miss / hit are timed separately).

Timer scope (time.perf_counter, wall clock):
  decode      PIL open + RGB conversion of an image file (image / easy_pre / self routes)
  preprocess  easy_pre only: grayscale, autocontrast, inversion, 2x LANCZOS, SHARPEN
  transcribe  engine call for one image (RapidOCR / EasyOCR incl. their own file decoding;
              self: chat template + processor + generate + decode, torch.cuda.synchronize()
              before the timer stops)
  assemble    OCR box sorting / joining into text (original rule)
  judge_AB/BA prompt build + chat template + processor + generate + verdict extraction,
              torch.cuda.synchronize() before the timer stops
  total       everything for the pair, including cache look-ups and bookkeeping in memory
              (file writes are outside the timer)
The scoring key is never opened here.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root

import argparse
import csv
import hashlib
import json
import os
import random
import resource
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
E3 = RUN.parents[1]
sys.path.insert(0, str(E3.parent / "common"))
import core  # noqa: E402
MODEL = "gemma4"  # judge of this run (E3 run 20261219_gemma4); the only change from the Qwen2.5-VL-7B run 20261216_main

PKG = core.PKG
ROUTES = ["image", "source", "rapid", "easy", "easy_pre", "self", "tess"]
OCR_ROUTES = ["rapid", "easy", "easy_pre", "self", "tess"]
# Protocol amendment 4: Tesseract route added (post hoc); this file is e3_run.py plus this route only.
TESS_BIN = _REPRO_ROOT + "/E2_E6/E3/env/tesseract/bin/tesseract"
TESS_ARGS = ["-l", "eng", "--psm", "6", "-c", "preserve_interword_spaces=1"]
REPEATS = 3
WARMUP = 30
SEED = 20261216
TRANSCRIBE_PROMPT = ("Transcribe only the visible code. Preserve indentation and line breaks. "
                     "Omit gutter line numbers. Do not repair, explain, or add Markdown fences.")
EASYOCR_MODEL_DIR = Path(_REPRO_ROOT + "/original_archive/current/results/"
                         "screenshot_only_ocr_clean_20260707/easyocr_model")
OCR_IMPL = PKG / "code/04_ocr_pipelines/run_clean_multi_ocr_experiment.py"
csv.field_size_limit(10**9)


def now_cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


class PowerSampler(threading.Thread):
    """GPU power (W) sampled every 0.5 s through NVML when the device allows it."""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples, self.ok, self.stop_flag = [], False, False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            pynvml.nvmlDeviceGetPowerUsage(self.h)
            self.ok = True
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)

    def run(self):
        while self.ok and not self.stop_flag:
            try:
                self.samples.append((time.perf_counter(), self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)

    def mean_between(self, t0, t1):
        v = [w for t, w in self.samples if t0 <= t <= t1]
        return (sum(v) / len(v), len(v)) if v else (None, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RUN / "raw")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--limit-pairs", type=int, default=0, help="pilot: first N pairs only")
    ap.add_argument("--routes", default=",".join(ROUTES))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    routes = args.routes.split(",")

    t_start = time.perf_counter()
    e1 = core.load_e1()
    import numpy as np
    import torch
    from PIL import Image

    # same CPU threading rule as the original EasyOCR CPU runs; set once for the whole process
    torch.set_num_threads(int(os.environ.get("EASYOCR_CPU_THREADS", "8")))
    torch.set_num_interop_threads(1)

    # ---------------- inputs (no scoring information)
    inv = dict(reversed(l.split("  ", 1)) for l in (E3 / "inputs.sha256").read_text().splitlines())
    images = {r["id"]: r["path"] for r in csv.DictReader(open(E3 / "images.csv"))}
    jobs = list(csv.DictReader(open(E3 / "jobs.csv")))
    assert len(jobs) == 10800
    pairs = []
    for j in jobs:
        if j["route"] == "image" and j["order"] == "AB":
            pairs.append({"pair": j["pair"], "language": j["language"], "X": j["first"], "Y": j["second"]})
    assert len(pairs) == 900
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]
    codes = e1.load_codes()
    p0 = e1.p0_template()
    for sid in {p[k] for p in pairs for k in ("X", "Y")}:
        if core.sha256_file(PKG / images[sid]) != inv[images[sid]]:
            raise RuntimeError(f"image hash drift {sid}")

    # ---------------- model
    t0 = time.perf_counter()
    session = e1.Session(MODEL)
    torch.cuda.synchronize()
    model_load_s = time.perf_counter() - t0
    tok = session.tokenizer
    src_tokens = {sid: len(tok.encode(codes[sid], add_special_tokens=False))
                  for sid in {p[k] for p in pairs for k in ("X", "Y")}}
    # transcription limit fixed by rule from the source lengths (protocol section 3)
    all_ids = sorted({r["first"] for r in jobs} | {r["second"] for r in jobs})
    max_src = max(len(tok.encode(codes[s], add_special_tokens=False)) for s in all_ids)
    self_limit = int(-(-1.25 * max_src // 64) * 64)

    # ---------------- OCR engines (original implementation imported read-only)
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_multi_ocr", OCR_IMPL)
    ocr_impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ocr_impl)
    engines, init_s = {}, {}

    def engine(route):
        if route in engines:
            return engines[route]
        t = time.perf_counter()
        if route == "tess":
            import subprocess
            engines[route] = subprocess.run([TESS_BIN, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
        elif route == "rapid":
            from rapidocr_onnxruntime import RapidOCR
            import rapidocr_onnxruntime.utils as _ru
            # Protocol amendment 1 (after pilot p1, before the main run): RapidOCR() defaults create one
            # onnxruntime thread per machine core (96) although the job is allowed only its Slurm cores,
            # which made the pilot 10 s per image. Only the thread count is set; models and options are unchanged.
            _n = int(os.environ.get("EASYOCR_CPU_THREADS", "8"))
            _orig = _ru.SessionOptions
            def _opts():
                o = _orig()
                o.intra_op_num_threads = _n
                o.inter_op_num_threads = 1
                return o
            _ru.SessionOptions = _opts
            try:
                engines[route] = RapidOCR()
            finally:
                _ru.SessionOptions = _orig
        else:
            if "easy" not in engines and "easy_pre" not in engines:
                import easyocr
                reader = easyocr.Reader(["en"], gpu=False, verbose=False, download_enabled=False,
                                        model_storage_directory=str(EASYOCR_MODEL_DIR),
                                        user_network_directory=str(EASYOCR_MODEL_DIR))
                engines["easy"] = engines["easy_pre"] = reader
        init_s[route] = time.perf_counter() - t
        return engines[route]

    def open_rgb(sid):
        with Image.open(PKG / images[sid]) as im:
            return im.convert("RGB").copy()

    def transcribe(route, sid):
        """-> dict(text, timings, status); no access to the source text."""
        path = str(PKG / images[sid])
        t = {"decode": 0.0, "preprocess": 0.0, "transcribe": 0.0, "assemble": 0.0}
        info = {"snippet": sid, "status": "ok", "error": None}
        try:
            if route == "tess":
                import subprocess
                engine(route)
                a = time.perf_counter()
                pr = subprocess.run([TESS_BIN, path, "stdout", *TESS_ARGS], capture_output=True, text=True,
                                    env={**os.environ, "OMP_THREAD_LIMIT": os.environ.get("EASYOCR_CPU_THREADS", "8")})
                t["transcribe"] = time.perf_counter() - a
                if pr.returncode != 0:
                    raise ValueError(f"tesseract rc={pr.returncode}: {pr.stderr[:300]}")
                text = pr.stdout.replace("\f", "")
                info.update(n_boxes=None, mean_confidence=None)
            elif route == "rapid":
                eng = engine(route)
                a = time.perf_counter()
                raw, _ = eng(path)
                t["transcribe"] = time.perf_counter() - a
                a = time.perf_counter()
                chunks, confs = [], []
                for item in raw or []:
                    box, text, conf = item[0], item[1], item[2]
                    ys = [float(q[1]) for q in box]; xs = [float(q[0]) for q in box]
                    chunks.append((min(ys), min(xs), str(text))); confs.append(float(conf))
                text = ocr_impl.sort_ocr_chunks(chunks)
                t["assemble"] = time.perf_counter() - a
                info.update(n_boxes=len(chunks), mean_confidence=float(np.mean(confs)) if confs else None)
            elif route in ("easy", "easy_pre"):
                eng = engine(route)
                if route == "easy_pre":
                    a = time.perf_counter()
                    arr = ocr_impl.preprocess_image(path)
                    t["preprocess"] = time.perf_counter() - a
                    inp = arr
                else:
                    inp = path
                a = time.perf_counter()
                raw = eng.readtext(inp, detail=1, paragraph=False)
                t["transcribe"] = time.perf_counter() - a
                a = time.perf_counter()
                chunks, confs = [], []
                for box, text, conf in raw:
                    ys = [float(q[1]) for q in box]; xs = [float(q[0]) for q in box]
                    chunks.append((min(ys), min(xs), str(text))); confs.append(float(conf))
                text = ocr_impl.sort_ocr_chunks(chunks)
                t["assemble"] = time.perf_counter() - a
                info.update(n_boxes=len(chunks), mean_confidence=float(np.mean(confs)) if confs else None)
            else:  # self
                a = time.perf_counter()
                img = open_rgb(sid)
                t["decode"] = time.perf_counter() - a
                a = time.perf_counter()
                g = core.generate(session, [{"type": "image", "image": img},
                                            {"type": "text", "text": TRANSCRIBE_PROMPT}],
                                  max_new_tokens=self_limit, extract=False)
                torch.cuda.synchronize()
                t["transcribe"] = time.perf_counter() - a
                text = g["raw_output"]
                info.update(gen_tokens=g["gen_tokens"], ended_with_eos=g["ended_with_eos"],
                            truncated=g["reached_max_new_tokens"] and not g["ended_with_eos"],
                            input_tokens=g["input_tokens"], n_image_tokens=g["n_image_tokens"])
                if info["truncated"]:
                    info["status"] = "truncated"
        except Exception as exc:  # noqa: BLE001
            if e1.infra_error(exc):
                raise
            text = ""
            info.update(status="engine_error", error=f"{type(exc).__name__}: {exc}"[:500])
        if info["status"] == "ok" and not text.strip():
            info["status"] = "empty"
        info.update(text=text, **{f"t_{k}": round(v, 5) for k, v in t.items()})
        return info

    def text_prompt(language, a, b):
        try:
            return e1.build_text_prompt(p0, language, a, b), False
        except ValueError:  # fence inside a transcript: keep the text untouched, flag the call
            head, tail = p0.split(e1.SPLIT_MARK)
            body = lambda c: c if c.endswith("\n") else c + "\n"  # noqa: E731
            return (head.format(language=language) + "Code A:\n```\n" + body(a) + "```\n\nCode B:\n```\n"
                    + body(b) + "```\n\n" + e1.SPLIT_MARK + tail), True

    def judge(content):
        a = time.perf_counter()
        info = core.generate(session, content)
        torch.cuda.synchronize()
        info.update(e1.add_effective(MODEL, info))
        return info, time.perf_counter() - a

    def run_pair(route, p, cache, tfile, rep, record=True):
        cpu0 = now_cpu()
        t_all = time.perf_counter()
        tm = {k: 0.0 for k in ("decode", "preprocess", "transcribe", "assemble", "cache_lookup",
                               "judge_AB", "judge_BA", "prompt_build")}
        miss = hit = 0
        texts, status, pending = {}, {}, []
        if route in OCR_ROUTES:
            for sid in (p["X"], p["Y"]):
                a = time.perf_counter()
                got = cache.get(sid)
                tm["cache_lookup"] += time.perf_counter() - a
                if got is None:
                    got = transcribe(route, sid)
                    cache[sid] = got
                    miss += 1
                    for k in ("decode", "preprocess", "transcribe", "assemble"):
                        tm[k] += got[f"t_{k}"]
                    pending.append(got)
                else:
                    hit += 1
                texts[sid], status[sid] = got["text"], got["status"]
        elif route == "source":
            texts = {p["X"]: codes[p["X"]], p["Y"]: codes[p["Y"]]}
        outs, fence_flag = {}, False
        judgeable = route in ("image", "source") or all(
            status[s] in ("ok", "truncated") for s in (p["X"], p["Y"]))
        if judgeable:
            for order, (f, s) in (("AB", (p["X"], p["Y"])), ("BA", (p["Y"], p["X"]))):
                a = time.perf_counter()
                if route == "image":
                    ia, ib = open_rgb(f), open_rgb(s)
                    tm["decode"] += time.perf_counter() - a
                    a = time.perf_counter()
                    content = [{"type": "text", "text": p0.format(language=p["language"])},
                               {"type": "text", "text": "Code A image:"}, {"type": "image", "image": ia},
                               {"type": "text", "text": "Code B image:"}, {"type": "image", "image": ib}]
                else:
                    prompt, fl = text_prompt(p["language"], texts[f], texts[s])
                    fence_flag |= fl
                    content = [{"type": "text", "text": prompt}]
                tm["prompt_build"] += time.perf_counter() - a
                info, dt = judge(content)
                tm[f"judge_{order}"] = dt
                outs[order] = {k: info.get(k) for k in (
                    "raw_output", "parsed_choice", "effective_margin", "logit_A", "logit_B",
                    "input_tokens", "gen_tokens", "reached_max_new_tokens", "input_ids_sha256",
                    "pixel_values_sha256", "verdict_token_id", "token_id_A", "token_id_B")}
                outs[order]["strict_choice"] = core.strict_choice(info["raw_output"])
        total = time.perf_counter() - t_all
        cpu = now_cpu() - cpu0
        if record:
            for got in pending:
                tfile.write(json.dumps({"repeat": rep, "route": route, **got}, ensure_ascii=True) + "\n")
            tfile.flush()
        return {"repeat": rep, "route": route, "pair": p["pair"], "language": p["language"],
                "X": p["X"], "Y": p["Y"], "judgeable": judgeable,
                "transcript_status": status or None, "fence_collision": fence_flag,
                "cache_miss": miss, "cache_hit": hit, "AB": outs.get("AB"), "BA": outs.get("BA"),
                **{f"t_{k}": round(v, 5) for k, v in tm.items()}, "t_total": round(total, 5),
                "cpu_s": round(cpu, 5), "created_at_utc": e1.now()}

    # ---------------- manifest
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"sessions": []}
    session_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
    power = PowerSampler()
    power.start()
    entry = {
        "session_id": session_id, "started_at_utc": e1.now(), "status": "running",
        "model_load_s": round(model_load_s, 2), "self_max_new_tokens": self_limit,
        "max_source_tokens": max_src, "transcribe_prompt": TRANSCRIBE_PROMPT,
        "routes": routes, "repeats": args.repeats, "n_pairs": len(pairs), "warmup_calls": WARMUP,
        "environment": e1.environment(session), "token_audit": session.token_audit(),
        "cpu_count_allowed": len(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads(),
        "power_sampling": power.ok, "power_error": getattr(power, "error", None),
        "easyocr_model_sha256": {f.name: core.sha256_file(f) for f in sorted(EASYOCR_MODEL_DIR.glob("*.pth"))},
        "ocr_impl_sha256": core.sha256_file(OCR_IMPL),
        "tesseract": {"bin": TESS_BIN, "args": TESS_ARGS},
        "code_sha256": {"e3_run_tess.py": core.sha256_file(Path(__file__)),
                        "core.py": core.sha256_file(Path(core.__file__)), "e1_run.py": core.E1_RUNNER_SHA},
        "p0_sha256": e1.P0_SHA, "text_template_sha256": core.sha256_text(e1.text_template_string(p0)),
        "generation": {"dtype": "bfloat16", "batch_size": 1, "do_sample": False, "judge_max_new_tokens": 24,
                       "seed": e1.SEED},
        "route_events": [],
    }
    try:
        import importlib.metadata as md
        entry["packages"] = {n: md.version(n) for n in ("rapidocr-onnxruntime", "onnxruntime", "easyocr",
                                                        "opencv-python", "opencv-python-headless")
                             if _has(md, n)}
    except Exception as exc:  # noqa: BLE001
        entry["packages"] = repr(exc)

    def save():
        entry["engine_init_s"] = {k: round(v, 3) for k, v in init_s.items()}
        manifest["sessions"] = [s for s in manifest["sessions"] if s["session_id"] != session_id] + [entry]
        tmp = man_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(man_path)

    save()
    print(f"E3 start pairs={len(pairs)} routes={routes} repeats={args.repeats} "
          f"self_limit={self_limit} model_load_s={model_load_s:.1f} power={power.ok}", flush=True)

    pair_path = out / "pair_calls.jsonl"
    trans_path = out / "transcripts.jsonl"
    done = e1.read_done(pair_path, ("repeat", "route", "pair"))
    prior = core.read_jsonl(trans_path) if trans_path.exists() else []

    # ---------------- warm-up: 30 pairs per route, nothing recorded, cache discarded
    t0 = time.perf_counter()
    for route in routes:
        tw = time.perf_counter()
        wc = {}
        for p in pairs[: max(1, WARMUP // 2)]:  # 15 pairs = 30 judge calls
            run_pair(route, p, wc, None, 0, record=False)
        entry["route_events"].append({"event": "warmup", "route": route,
                                      "wall_s": round(time.perf_counter() - tw, 2)})
    entry["warmup_s"] = round(time.perf_counter() - t0, 1)
    save()
    print(f"E3 warmup done {entry['warmup_s']} s", flush=True)

    with open(pair_path, "a", encoding="utf-8") as pf, open(trans_path, "a", encoding="utf-8") as tf:
        for rep in range(1, args.repeats + 1):
            order = routes[:]
            random.Random(SEED + rep).shuffle(order)
            for route in order:
                todo = [p for p in pairs if (rep, route, p["pair"]) not in done]
                if not todo:
                    continue
                resumed = len(todo) != len(pairs)
                cache = {t["snippet"]: t for t in prior if t["repeat"] == rep and t["route"] == route}
                torch.cuda.reset_peak_memory_stats()
                w0, c0 = time.perf_counter(), now_cpu()
                for n, p in enumerate(todo, 1):
                    row = e1.call_with_retry(lambda: run_pair(route, p, cache, tf, rep),
                                             out / "errors.jsonl",
                                             {"repeat": rep, "route": route, "pair": p["pair"]})[0]
                    row["resumed_route"] = resumed
                    pf.write(json.dumps(row, ensure_ascii=True) + "\n")
                    pf.flush()
                    if n % 100 == 0 or n == len(todo):
                        el = time.perf_counter() - w0
                        print(f"PROGRESS rep={rep} route={route} {n}/{len(todo)} "
                              f"{el / n:.3f} s/pair eta_min={(len(todo) - n) * el / n / 60:.1f}", flush=True)
                w1 = time.perf_counter()
                pw, npw = power.mean_between(w0, w1)
                entry["route_events"].append({
                    "event": "route", "repeat": rep, "route": route, "position_in_repeat": order.index(route),
                    "pairs": len(todo), "resumed": resumed, "wall_s": round(w1 - w0, 2),
                    "cpu_s": round(now_cpu() - c0, 2),
                    "peak_vram_allocated_mib": int(torch.cuda.max_memory_allocated() // 2**20),
                    "peak_vram_reserved_mib": int(torch.cuda.max_memory_reserved() // 2**20),
                    "peak_rss_mib_process_so_far": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024),
                    "mean_gpu_power_w": pw, "power_samples": npw})
                save()
    power.stop_flag = True
    entry.update(status="complete", finished_at_utc=e1.now(),
                 total_wall_s=round(time.perf_counter() - t_start, 1))
    save()
    print(f"E3_RUN_DONE total_wall_s={entry['total_wall_s']}", flush=True)
    return 0


def _has(md, name):
    try:
        md.version(name)
        return True
    except Exception:  # noqa: BLE001
        return False


if __name__ == "__main__":
    raise SystemExit(main())
