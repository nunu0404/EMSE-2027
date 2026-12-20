#!/usr/bin/env python3
"""E1 runner: text-input inference and image replay for the five RQ1 judges.

Model loading, chat-template calls, generation arguments and verdict-logit
extraction are imported from the original RQ1 runners (read-only) so that the
only thing that differs between the archived image calls and the new text
calls is the user-message content.

  mode=text    one order (AB or BA) per process, raw code in fenced blocks
  mode=replay  60 archived image calls (30 pairs x 2 orders) re-run for audit

The runner never reads ratings, labels, difficulty or the scoring key.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../.."))  # package root
_HF_HOME = __import__("os").environ.get("HF_HOME") or __import__("os").path.expanduser("~/.cache/huggingface")  # Hugging Face cache of the machine that runs this

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into the original tree

EXP = Path(_REPRO_ROOT + "")
E1 = EXP / "E1_text_vs_image"
SPEC = E1 / "inputs"
PKG = EXP / "original_archive"
RES = E1 / "results"
IMAGE_DIR = PKG / "images/rq2_rendering_grid/monokai_dark__fs20__wrap80__lnon"
P0_PATH = PKG / "config/prompts/prompt_B_readability_judge.txt"
SNIPPETS = PKG / "data/snippets/snippets_552_with_human_ratings.csv"

ORIG = {
    "july_runner": (EXP / "results/rq1_model_battery_3lang_20260723/code/run_rq1_vlm.py",
                    "abd0e00b501e43a66b6f6fe9e9395ae41b23b73e31bd354e194a35fa4c6e3ff3"),
    "july_pilot": (EXP / "results/protocol_unified_3lang_20260720/code/run_logit_pilot.py",
                   "9ede213223341612d6731c6708b92e0dd9cfc00baae72664b2528472edd78523"),
    "july_judge": (EXP / "experiments/rq0_viability/scripts/run_judge_pairs.py",
                   "cdbc524640db129a23d5f9c7e7fb31266725a451736411f0f886acb6481fd169"),
    "aug_runner": (EXP / "results/latest_vlm_extension_20260830/code/run_primary.py",
                   "67a2b6538a54f9ab11178df303ca79c2c91f5b65b16dac7a84158114e8990f03"),
}
P0_SHA = "1eb486ba7a7f1908b4279446aec106117fd209d410f7309ca2c5a64bcb978ae1"

MODELS = {
    "qwen": dict(id="Qwen/Qwen2.5-VL-7B-Instruct",
                 revision="cc594898137f460bfe9f0759e9844b3ce807cfb5", family="july_qwen"),
    "gemma": dict(id="google/gemma-3-12b-it",
                  revision="96b6f1eccf38110c56df3a15bffe176da04bfd80", family="july_generic"),
    "qwen3": dict(id="Qwen/Qwen3-VL-8B-Instruct",
                  revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", family="aug"),
    "gemma4": dict(id="google/gemma-4-12B-it",
                   revision="707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7", family="aug"),
    "internvl3_5": dict(id="OpenGVLab/InternVL3_5-8B-HF",
                        revision="741a7d03020411e666c6109218ab71e08151ef86", family="aug"),
}
SNAPSHOT_BASES = [
    Path(_HF_HOME + ""),
    Path(_HF_HOME + "/hub"),
    Path.home() / ".cache/huggingface/hub",
    Path(_HF_HOME + "/hub"),  # pinned revisions re-downloaded 2026-12-16
]
MAX_NEW_TOKENS = 24
SEED = 42
FENCE = "```"
SPLIT_MARK = "Return exactly one line:"
TEXT_BLOCK = "Code A:\n" + FENCE + "\n{code_a}" + FENCE + "\n\nCode B:\n" + FENCE + "\n{code_b}" + FENCE + "\n\n"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_module(name: str, key: str):
    path, digest = ORIG[key]
    actual = sha256_file(path)
    if actual != digest:
        raise RuntimeError(f"original module drift: {path} {actual}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def snapshot_path(model_id: str, revision: str) -> Path:
    org, name = model_id.split("/", 1)
    for base in SNAPSHOT_BASES:
        candidate = base / f"models--{org}--{name}" / "snapshots" / revision
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return candidate
    raise FileNotFoundError(f"pinned snapshot absent: {model_id}@{revision}")


# --------------------------------------------------------------------------
# Prompt construction (text condition)
# --------------------------------------------------------------------------
def p0_template() -> str:
    if sha256_file(P0_PATH) != P0_SHA:
        raise RuntimeError("P0 prompt drift")
    return P0_PATH.read_text(encoding="utf-8").rstrip("\n")


def code_block_body(code: str) -> str:
    """Raw code verbatim; one newline is appended only when the code has none at the end."""
    if FENCE in code:
        raise ValueError("fence collision inside code")
    return code if code.endswith("\n") else code + "\n"


def build_text_prompt(p0: str, language: str, code_a: str, code_b: str) -> str:
    if p0.count(SPLIT_MARK) != 1:
        raise RuntimeError("P0 split marker must occur exactly once")
    head, tail = p0.split(SPLIT_MARK)
    # language is formatted into P0 exactly as the image runners did; the code is
    # concatenated afterwards and never passes through str.format.
    head = head.format(language=language)
    block = (
        "Code A:\n" + FENCE + "\n" + code_block_body(code_a) + FENCE + "\n\n"
        "Code B:\n" + FENCE + "\n" + code_block_body(code_b) + FENCE + "\n\n"
    )
    return head + block + SPLIT_MARK + tail


def text_template_string(p0: str) -> str:
    head, tail = p0.split(SPLIT_MARK)
    return head + TEXT_BLOCK + SPLIT_MARK + tail


def load_codes() -> dict[str, str]:
    codes = {}
    with open(SNIPPETS, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            codes[row["rq0_id"]] = row["raw_code"]  # only id and raw code are kept
    if len(codes) != 552:
        raise RuntimeError("snippet table drift")
    return codes


def load_jobs(order: str) -> list[dict]:
    with open(SPEC / f"jobs_{order}.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 9000 or any(r["order"] != order for r in rows):
        raise RuntimeError("jobs file drift")
    return rows


# --------------------------------------------------------------------------
# Hooks
# --------------------------------------------------------------------------
class TopKHook:
    """Read-only top-5 over the full vocabulary at every generation step."""

    def __init__(self, model):
        language_model = getattr(model, "language_model", None)
        lm_head = getattr(model, "lm_head", None)
        if lm_head is None and language_model is not None:
            lm_head = getattr(language_model, "lm_head", None)
        if lm_head is None:
            raise AttributeError("no lm_head")
        self.steps: list[tuple[list[int], list[float]]] = []
        self.handle = lm_head.register_forward_hook(self._hook)

    def _hook(self, _m, _i, output):
        logits = output[0] if isinstance(output, tuple) else output
        top = logits[0, -1].detach().float().topk(5)
        self.steps.append((top.indices.cpu().tolist(), top.values.cpu().tolist()))

    def remove(self):
        self.handle.remove()


def topk_info(tokenizer, steps, verdict_index):
    if verdict_index is None or verdict_index >= len(steps):
        return {"top5_ids": None, "top5_logits": None, "top5_tokens": None}
    ids, values = steps[verdict_index]
    return {
        "top5_ids": ids,
        "top5_logits": values,
        "top5_tokens": [tokenizer.convert_ids_to_tokens(i) for i in ids],
    }


# --------------------------------------------------------------------------
# Model sessions
# --------------------------------------------------------------------------
class Session:
    def __init__(self, key: str):
        import torch

        self.torch = torch
        self.key = key
        cfg = MODELS[key]
        self.cfg = cfg
        self.snapshot = snapshot_path(cfg["id"], cfg["revision"])
        fam = cfg["family"]
        if fam == "july_qwen":
            self.runner = load_module("e1_july_judge", "july_judge")
            self.pilot = load_module("e1_july_pilot", "july_pilot")
            self.runner.set_global_seed(SEED)
            self.judge = self.runner.DirectQwenVLJudge(
                str(self.snapshot), "cuda:0", "bf16", MAX_NEW_TOKENS, 0.0, 1.0
            )
            self.model = self.judge.model
            self.processor = self.judge.processor
        elif fam == "july_generic":
            self.rq = load_module("e1_july_runner", "july_runner")
            self.adapter = self.rq.GenericHFAdapter(self.snapshot, MAX_NEW_TOKENS)
            self.model = self.adapter.model
            self.processor = self.adapter.processor
        else:
            self.rp = load_module("e1_aug_runner", "aug_runner")
            self.adapter = self.rp.ModelAdapter(key, self.snapshot)
            self.model = self.adapter.model
            self.processor = self.adapter.processor
        self.tokenizer = self.processor.tokenizer
        self.device = getattr(self.model, "device", next(self.model.parameters()).device)

    # ---- token audit ----------------------------------------------------
    def token_audit(self) -> dict:
        tok = self.tokenizer
        out = {}
        for text in (" A", " B", "A", "B"):
            ids = tok.encode(text, add_special_tokens=False)
            out[repr(text)] = {"ids": ids, "tokens": tok.convert_ids_to_tokens(ids)}
        for text in ("FINAL_VERDICT: A", "FINAL_VERDICT: B"):
            ids = tok.encode(text, add_special_tokens=False)
            out[text] = {"ids": ids, "tokens": tok.convert_ids_to_tokens(ids)}
        return out

    # ---- text -----------------------------------------------------------
    def generate_text(self, prompt: str) -> dict:
        torch = self.torch
        fam = self.cfg["family"]
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        if fam == "july_qwen":
            chat_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[chat_text], return_tensors="pt")
        elif fam == "july_generic":
            inputs = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            )
        else:
            kwargs = dict(tokenize=True, add_generation_prompt=True,
                          return_dict=True, return_tensors="pt")
            if self.key == "gemma4":
                kwargs["enable_thinking"] = False
            inputs = self.processor.apply_chat_template(messages, **kwargs)
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        input_length = int(inputs["input_ids"].shape[-1])
        input_ids_sha = hashlib.sha256(
            ",".join(map(str, inputs["input_ids"][0].tolist())).encode()
        ).hexdigest()

        topk = TopKHook(self.model)
        try:
            if fam == "july_qwen":
                hook, captured = self.pilot.capture_lm_head_scores(self.model, self.tokenizer)
                try:
                    with torch.no_grad():
                        output = self.model.generate(
                            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
                        )
                finally:
                    hook.remove()
                token_ids = output[0, input_length:].tolist()
                info = self.pilot.extract_hook_logits(self.tokenizer, token_ids, captured)
            elif fam == "july_generic":
                with torch.no_grad():
                    output = self.model.generate(
                        **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                        return_dict_in_generate=True, output_scores=True,
                    )
                token_ids = output.sequences[0, input_length:].tolist()
                info = self.rq.extract_score_logits(self.tokenizer, token_ids, list(output.scores))
            else:
                hook, captured = self.rp.capture_lm_head_scores(self.model, self.tokenizer)
                try:
                    with torch.inference_mode():
                        output = self.model.generate(
                            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                            return_dict_in_generate=True,
                        )
                finally:
                    hook.remove()
                token_ids = output.sequences[0, input_length:].tolist()
                info = self.rp.extract_hook_logits(self.tokenizer, token_ids, captured)
        finally:
            topk.remove()
        raw = self.processor.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        info.update(topk_info(self.tokenizer, topk.steps, info.get("verdict_token_index")))
        info.update({
            "raw_output": raw,
            "gen_token_ids": token_ids,
            "gen_tokens": len(token_ids),
            "reached_max_new_tokens": len(token_ids) >= MAX_NEW_TOKENS,
            "input_tokens": input_length,
            "input_ids_sha256": input_ids_sha,
        })
        return info

    # ---- image (original code path, unchanged) ----------------------------
    def generate_image(self, prompt: str, image_a, image_b) -> dict:
        fam = self.cfg["family"]
        if fam == "july_qwen":
            _, info = self.pilot.qwen_generate(self.judge, prompt, image_a, image_b)
        elif fam == "july_generic":
            _, info = self.adapter.generate(prompt, image_a, image_b)
        else:
            info = self.adapter.generate(prompt, image_a, image_b)
        info.setdefault("reached_max_new_tokens", info.get("gen_tokens", 0) >= MAX_NEW_TOKENS)
        return info


def add_effective(key: str, info: dict) -> dict:
    """raw_* = value read by the original capture; effective_* = model-effective.

    Only Gemma-4 applies a final soft cap after the LM head; it is applied
    exactly once here, in BF16, as in materialize_effective_logits.py.
    """
    import torch

    a, b = info.get("logit_A"), info.get("logit_B")
    out = {"raw_logit_A": a, "raw_logit_B": b, "raw_margin": info.get("margin")}
    if a is None or b is None:
        out.update(effective_logit_A=None, effective_logit_B=None, effective_margin=None,
                   effective_logit_tie=None, effective_argmax_choice=None,
                   effective_argmax_matches_parsed=False,
                   effective_logit_source="unavailable_parse_failure")
        return out
    if key == "gemma4":
        v = torch.tanh(torch.tensor([a, b], dtype=torch.bfloat16) / 30.0) * 30.0
        ea, eb = float(v[0]), float(v[1])
        source = "lm_head_hook_plus_gemma4_bf16_30xtanh_logit_over_30"
    else:
        ea, eb = float(a), float(b)
        source = info.get("capture_method", "unknown")
    argmax = "A" if ea >= eb else "B"
    out.update(effective_logit_A=ea, effective_logit_B=eb, effective_margin=ea - eb,
               effective_logit_tie=(ea == eb), effective_argmax_choice=argmax,
               effective_argmax_matches_parsed=(argmax == info.get("parsed_choice")),
               effective_logit_source=source)
    return out


# --------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------
def read_done(path: Path, key_fields: tuple[str, ...]) -> set:
    done = set()
    if not path.exists():
        return done
    data = path.read_bytes()
    lines = data.split(b"\n")
    good = 0
    for i, line in enumerate(lines):
        if not line.strip():
            good += len(line) + 1
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise RuntimeError(f"corrupt line {i + 1} in {path}")
            # torn final line from an interrupted write: drop it, keep a copy
            path.with_suffix(".torn").write_bytes(line)
            with open(path, "r+b") as f:
                f.truncate(good)
            break
        key = tuple(row[k] for k in key_fields)
        if key in done:
            raise RuntimeError(f"duplicate key {key} in {path}")
        done.add(key)
        good += len(line) + 1
    return done


def environment(session: Session) -> dict:
    import accelerate
    import tokenizers
    import torch
    import transformers
    import PIL

    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
             "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    except Exception as exc:  # noqa: BLE001
        smi = [f"nvidia-smi failed: {exc}"]
    return {
        "python_executable": os.path.realpath(sys.executable),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__, "accelerate": accelerate.__version__,
        "tokenizers": tokenizers.__version__, "pillow": PIL.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_name": torch.cuda.get_device_name(0),
        "cuda_total_memory_mib": torch.cuda.get_device_properties(0).total_memory // 2**20,
        "nvidia_smi": smi,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "model_snapshot": str(session.snapshot),
        "tokenizer_class": type(session.tokenizer).__name__,
        "model_class": type(session.model).__name__,
        "generation_config": json.loads(session.model.generation_config.to_json_string()),
    }


def infra_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}"
    return any(s in text for s in ("CUDA", "cuDNN", "out of memory", "OutOfMemory", "NVML"))


def call_with_retry(fn, err_path: Path, key: dict, max_attempts: int = 3):
    history = []
    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt, history
        except Exception as exc:  # noqa: BLE001
            record = {**key, "attempt": attempt, "error_type": type(exc).__name__,
                      "error": str(exc)[:2000], "traceback": traceback.format_exc()[-4000:],
                      "infra_error": infra_error(exc), "at_utc": now()}
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            history.append({k: record[k] for k in ("attempt", "error_type", "at_utc")})
            if not infra_error(exc) or attempt == max_attempts:
                raise
            import torch

            torch.cuda.empty_cache()
            time.sleep(5)
    raise RuntimeError("unreachable")


def update_manifest(path: Path, base: dict, session_entry: dict) -> None:
    manifest = json.loads(path.read_text()) if path.exists() else {**base, "sessions": []}
    for k, v in base.items():
        if k in manifest and manifest[k] != v and k not in ("updated_at_utc",):
            raise RuntimeError(f"manifest drift on {k}: {manifest[k]!r} != {v!r}")
        manifest[k] = v
    sessions = [s for s in manifest["sessions"] if s["session_id"] != session_entry["session_id"]]
    sessions.append(session_entry)
    manifest["sessions"] = sessions
    manifest["updated_at_utc"] = now()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------------
# Modes
# --------------------------------------------------------------------------
def image_digests() -> dict[str, str]:
    digests = {}
    for line in (SPEC / "replay.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if rel.endswith(".png"):
            digests[Path(rel).stem] = digest
    if len(digests) != 552:
        raise RuntimeError("image inventory drift")
    return digests


def open_verified_image(snippet_id: str, digests: dict[str, str]):
    from PIL import Image

    path = IMAGE_DIR / f"{snippet_id}.png"
    if sha256_file(path) != digests[snippet_id]:
        raise RuntimeError(f"image hash drift: {path}")
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def run_text(args) -> int:
    """Text calls (mode=text) or same-environment image re-run (mode=image)."""
    import torch

    modality = args.mode
    digests = image_digests() if modality == "image" else None
    p0 = p0_template()
    template = text_template_string(p0)
    codes = load_codes()
    jobs = load_jobs(args.order)
    pilot_jobs = [j for j in jobs if j["pilot"] == "True"]
    rest = [j for j in jobs if j["pilot"] != "True"]
    plan = pilot_jobs if args.subset == "pilot" else pilot_jobs + rest
    raw_dir = RES / "raw" / args.model
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{modality}_{args.order}.jsonl"
    err_path = raw_dir / f"{modality}_{args.order}.errors.jsonl"
    done = read_done(raw_path, ("protocol_pair_id", "order"))
    todo = [j for j in plan if (j["protocol_pair_id"], args.order) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"E1 {modality} model={args.model} order={args.order} subset={args.subset} "
          f"done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return 0

    session = Session(args.model)
    env = environment(session)
    session_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
    base = {
        "experiment": "E1", "modality": modality, "model_key": args.model,
        "model_id": session.cfg["id"], "model_revision": session.cfg["revision"],
        "tokenizer_revision": session.cfg["revision"], "order": args.order,
        "image_condition": ("monokai_dark__fs20__wrap80__lnon, two separate PNGs, original "
                            "image code path" if modality == "image" else None),
        "p0_sha256": P0_SHA, "text_template_sha256": sha256_text(template),
        "runner_sha256": sha256_file(Path(__file__)),
        "original_modules": {k: {"path": str(p), "sha256": d} for k, (p, d) in ORIG.items()},
        "jobs_sha256": sha256_file(SPEC / f"jobs_{args.order}.csv"),
        "snippets_sha256": sha256_file(SNIPPETS),
        "generation": {"dtype": "bfloat16", "batch_size": 1, "do_sample": False,
                       "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED,
                       "thinking": False, "truncation": "none"},
        "token_audit": session.token_audit(),
    }
    entry = {"session_id": session_id, "subset": args.subset, "started_at_utc": now(),
             "calls_at_start": len(done), "environment": env, "status": "running"}
    man_path = RES / "manifests" / f"{args.model}_{modality}_{args.order}.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    update_manifest(man_path, base, entry)

    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    written = 0
    with open(raw_path, "a", encoding="utf-8") as handle:
        for job in todo:
            pid, first, second, language = (job["protocol_pair_id"], job["first"],
                                            job["second"], job["language"])
            if modality == "text":
                prompt = build_text_prompt(p0, language, codes[first], codes[second])
                call = lambda: session.generate_text(prompt)  # noqa: E731
            else:
                prompt = p0.format(language=language)
                image_a = open_verified_image(first, digests)
                image_b = open_verified_image(second, digests)
                call = lambda: session.generate_image(prompt, image_a, image_b)  # noqa: E731
            t0 = time.perf_counter()
            info, attempts, history = call_with_retry(
                call, err_path,
                {"model_key": args.model, "modality": modality,
                 "protocol_pair_id": pid, "order": args.order})
            latency = time.perf_counter() - t0
            parsed = info.get("parsed_choice")
            row = {
                "experiment": "E1", "model_key": args.model, "modality": modality,
                "protocol_pair_id": pid, "order": args.order,
                "language": language, "pilot": job["pilot"] == "True",
                "snippet_first": first, "snippet_second": second,
                "chosen_snippet": {"A": first, "B": second}.get(parsed),
                "parse_status": "parsed" if parsed in ("A", "B") else "parse_failure",
                **info, **add_effective(args.model, info),
                "model_id": session.cfg["id"], "model_revision": session.cfg["revision"],
                "tokenizer_revision": session.cfg["revision"],
                "p0_sha256": P0_SHA, "text_template_sha256": base["text_template_sha256"],
                "prompt_sha256": sha256_text(prompt), "prompt_chars": len(prompt),
                "seed": SEED, "attempts": attempts, "retry_history": history,
                "latency_s": round(latency, 4), "session_id": session_id,
                "created_at_utc": now(),
            }
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            handle.flush()
            written += 1
            if written % 100 == 0 or written == len(todo):
                elapsed = time.monotonic() - start
                rate = written / elapsed
                print(f"PROGRESS {modality} model={args.model} order={args.order} "
                      f"{written}/{len(todo)} rate={rate:.3f}/s "
                      f"eta_min={(len(todo) - written) / rate / 60:.1f} "
                      f"peak_mem_mib={torch.cuda.max_memory_allocated() // 2**20} "
                      f"parsed={parsed}", flush=True)
            if written % 1000 == 0:
                entry.update(calls_written=written, elapsed_s=round(time.monotonic() - start, 1))
                update_manifest(man_path, base, entry)
    entry.update(status="complete", calls_written=written,
                 elapsed_s=round(time.monotonic() - start, 1),
                 peak_memory_mib=int(torch.cuda.max_memory_allocated() // 2**20),
                 finished_at_utc=now())
    update_manifest(man_path, base, entry)
    print(f"E1_{modality.upper()}_DONE model={args.model} order={args.order} subset={args.subset} "
          f"written={written} elapsed_s={entry['elapsed_s']}", flush=True)
    return 0


def run_replay(args) -> int:
    import torch
    from PIL import Image

    p0 = p0_template()
    with open(E1 / "config/replay_pairs.csv", encoding="utf-8", newline="") as f:
        pairs = list(csv.DictReader(f))
    digests = {}
    for line in (SPEC / "replay.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if rel.endswith(".png"):
            digests[Path(rel).stem] = digest
    raw_dir = RES / "raw" / args.model
    raw_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    raw_path = raw_dir / f"image_replay{tag}.jsonl"
    err_path = raw_dir / f"image_replay{tag}.errors.jsonl"
    done = read_done(raw_path, ("protocol_pair_id", "order"))
    todo = [(p, o) for p in pairs for o in ("AB", "BA") if (p["protocol_pair_id"], o) not in done]
    print(f"E1 replay model={args.model} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return 0
    session = Session(args.model)
    env = environment(session)
    session_id = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{int(time.time())}"
    base = {"experiment": "E1", "modality": "image_replay", "model_key": args.model,
            "model_id": session.cfg["id"], "model_revision": session.cfg["revision"],
            "p0_sha256": P0_SHA, "runner_sha256": sha256_file(Path(__file__)),
            "original_modules": {k: {"path": str(p), "sha256": d} for k, (p, d) in ORIG.items()},
            "token_audit": session.token_audit()}
    entry = {"session_id": session_id, "started_at_utc": now(), "environment": env,
             "status": "running"}
    man_path = RES / "manifests" / f"{args.model}_image_replay{tag}.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    update_manifest(man_path, base, entry)

    def open_image(snippet_id: str):
        path = IMAGE_DIR / f"{snippet_id}.png"
        if sha256_file(path) != digests[snippet_id]:
            raise RuntimeError(f"image hash drift: {path}")
        with Image.open(path) as image:
            return image.convert("RGB").copy()

    start = time.monotonic()
    with open(raw_path, "a", encoding="utf-8") as handle:
        for pair, order in todo:
            first, second = ((pair["snippet_i"], pair["snippet_j"]) if order == "AB"
                             else (pair["snippet_j"], pair["snippet_i"]))
            prompt = p0.format(language=pair["language"])
            image_a, image_b = open_image(first), open_image(second)
            t0 = time.perf_counter()
            info, attempts, history = call_with_retry(
                lambda: session.generate_image(prompt, image_a, image_b), err_path,
                {"model_key": args.model, "modality": "image_replay",
                 "protocol_pair_id": pair["protocol_pair_id"], "order": order})
            latency = time.perf_counter() - t0
            row = {"experiment": "E1", "model_key": args.model, "modality": "image_replay",
                   "protocol_pair_id": pair["protocol_pair_id"], "order": order,
                   "language": pair["language"], "snippet_first": first,
                   "snippet_second": second,
                   "image_first_sha256": digests[first], "image_second_sha256": digests[second],
                   **info, **add_effective(args.model, info),
                   "attempts": attempts, "retry_history": history,
                   "latency_s": round(latency, 4), "session_id": session_id,
                   "created_at_utc": now()}
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            handle.flush()
    entry.update(status="complete", elapsed_s=round(time.monotonic() - start, 1),
                 peak_memory_mib=int(torch.cuda.max_memory_allocated() // 2**20),
                 finished_at_utc=now())
    update_manifest(man_path, base, entry)
    print(f"E1_REPLAY_DONE model={args.model} calls={len(todo)} "
          f"elapsed_s={entry['elapsed_s']}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--mode", required=True, choices=["text", "image", "replay"])
    parser.add_argument("--order", choices=["AB", "BA"])
    parser.add_argument("--subset", choices=["pilot", "all"], default="pilot")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", default="", help="suffix for an extra replay run")
    args = parser.parse_args()
    if args.mode in ("text", "image"):
        if not args.order:
            parser.error("--order is required for text and image modes")
        return run_text(args)
    return run_replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
