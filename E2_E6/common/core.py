#!/usr/bin/env python3
"""Shared inference core for E2, E3 and E5.

Model loading, chat-template calls, generation arguments and verdict-logit
capture are the ones the E1 runner uses (which imports the original RQ1 runners
read-only, hash-pinned).  The only generalisation is that the user message is
an arbitrary list of text / image blocks, so that the same code serves

  * the original RQ1 layout  [P0, "Code A image:", img, "Code B image:", img]
  * relabelled layouts (E2), a single text block (source / transcript routes)
  * single-image transcription (E3, no verdict extraction)

The module never reads ratings, labels, difficulty or any scoring key.
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../.."))  # package root

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True

EXP = Path(_REPRO_ROOT + "")
PKG = EXP / "original_archive"
E1_RUNNER = EXP / "E1_text_vs_image/code/e1_run.py"
E1_RUNNER_SHA = "03157881f94a5f02dd01e0a0938316b96a8f3488360b8d75e5abe995dd5f646c"
STRICT = {"FINAL_VERDICT: A": "A", "FINAL_VERDICT: B": "B"}
IMAGE_TOKEN_STRINGS = ("<|image_pad|>", "<image_soft_token>", "<IMG_CONTEXT>", "<|image|>")
LABEL_RE = re.compile(r"Code ([AB])(?: image)?:")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_e1():
    actual = sha256_file(E1_RUNNER)
    if actual != E1_RUNNER_SHA:
        raise RuntimeError(f"E1 runner drift: {actual}")
    spec = importlib.util.spec_from_file_location("e1_run", E1_RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules["e1_run"] = module
    spec.loader.exec_module(module)
    return module


def strict_choice(raw_output: str):
    """Only the exact line FINAL_VERDICT: A / FINAL_VERDICT: B (after strip) is valid."""
    return STRICT.get((raw_output or "").strip())


def image_token_ids(tokenizer) -> list[int]:
    vocab = tokenizer.get_vocab()
    return [vocab[s] for s in IMAGE_TOKEN_STRINGS if s in vocab]


def token_runs(ids: list[int], wanted: set[int]) -> list[list[int]]:
    """[start, length] of each maximal run of image placeholder tokens."""
    runs, start = [], None
    for i, t in enumerate(ids):
        if t in wanted:
            if start is None:
                start = i
        elif start is not None:
            runs.append([start, i - start])
            start = None
    if start is not None:
        runs.append([start, len(ids) - start])
    return runs


def input_audit(session, input_ids: list[int], image_ids: set[int]) -> dict:
    """What the model actually received: label order and image-token layout."""
    tok = session.tokenizer
    decoded = tok.decode(input_ids, skip_special_tokens=False)
    labels = [(m.group(1), m.start()) for m in LABEL_RE.finditer(decoded)]
    runs = token_runs(input_ids, image_ids)
    # token index of each label = number of tokens whose decoded prefix ends before it
    label_tok = []
    for letter, _ in labels:
        target = tok.encode(f"Code {letter}", add_special_tokens=False)
        pos = [i for i in range(len(input_ids) - len(target) + 1)
               if input_ids[i:i + len(target)] == target]
        label_tok.append(pos)
    return {
        "input_label_sequence": "".join(l for l, _ in labels),
        "input_label_token_positions": label_tok,
        "image_token_runs": runs,
        "n_image_tokens": sum(r[1] for r in runs),
    }


def generate(session, content: list[dict], max_new_tokens: int = 24, extract: bool = True,
             keep_decoded_input: bool = False) -> dict:
    """One independent chat with a single user message made of `content` blocks.

    Mirrors e1_run.Session.generate_text / the original image adapters: the same
    apply_chat_template call, the same generate() arguments and the same
    verdict-logit capture per model family.
    """
    e1 = sys.modules["e1_run"]
    torch = session.torch
    fam = session.cfg["family"]
    images = [c["image"] for c in content if c["type"] == "image"]
    messages = [{"role": "user", "content": content}]
    if fam == "july_qwen":
        chat_text = session.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        if images:
            inputs = session.processor(text=[chat_text], images=images, return_tensors="pt")
        else:
            inputs = session.processor(text=[chat_text], return_tensors="pt")
    elif fam == "july_generic":
        inputs = session.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt")
    else:
        kwargs = dict(tokenize=True, add_generation_prompt=True,
                      return_dict=True, return_tensors="pt")
        if session.key == "gemma4":
            kwargs["enable_thinking"] = False
        inputs = session.processor.apply_chat_template(messages, **kwargs)

    pixel_sha = None
    for name in ("pixel_values", "pixel_values_videos"):
        if name in inputs and hasattr(inputs[name], "numpy"):
            pixel_sha = hashlib.sha256(
                inputs[name].to(torch.float32).contiguous().numpy().tobytes()).hexdigest()
            pixel_shape = list(inputs[name].shape)
            break
    else:
        pixel_shape = None
    ids_list = inputs["input_ids"][0].tolist()
    input_length = len(ids_list)
    audit = input_audit(session, ids_list, set(image_token_ids(session.tokenizer)))
    inputs = {k: (v.to(session.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    topk = e1.TopKHook(session.model) if extract else None
    try:
        if fam == "july_qwen":
            hook, captured = session.pilot.capture_lm_head_scores(session.model, session.tokenizer)
            try:
                with torch.no_grad():
                    output = session.model.generate(
                        **inputs, max_new_tokens=max_new_tokens, do_sample=False)
            finally:
                hook.remove()
            token_ids = output[0, input_length:].tolist()
            info = (session.pilot.extract_hook_logits(session.tokenizer, token_ids, captured)
                    if extract else {})
        elif fam == "july_generic":
            with torch.no_grad():
                output = session.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                    return_dict_in_generate=True, output_scores=True)
            token_ids = output.sequences[0, input_length:].tolist()
            info = (session.rq.extract_score_logits(session.tokenizer, token_ids,
                                                    list(output.scores)) if extract else {})
        else:
            hook, captured = session.rp.capture_lm_head_scores(session.model, session.tokenizer)
            try:
                with torch.inference_mode():
                    output = session.model.generate(
                        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                        return_dict_in_generate=True)
            finally:
                hook.remove()
            token_ids = output.sequences[0, input_length:].tolist()
            info = (session.rp.extract_hook_logits(session.tokenizer, token_ids, captured)
                    if extract else {})
    finally:
        if topk is not None:
            topk.remove()
    raw = session.processor.decode(
        token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if extract:
        info.update(e1.topk_info(session.tokenizer, topk.steps, info.get("verdict_token_index")))
        raw = raw.strip()
    eos_ids = session.model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    info.update({
        "raw_output": raw,
        "gen_token_ids": token_ids if extract else None,
        "gen_tokens": len(token_ids),
        "ended_with_eos": bool(token_ids) and token_ids[-1] in eos_ids,
        "reached_max_new_tokens": len(token_ids) >= max_new_tokens,
        "input_tokens": input_length,
        "input_ids_sha256": hashlib.sha256(",".join(map(str, ids_list)).encode()).hexdigest(),
        "pixel_values_sha256": pixel_sha,
        "pixel_values_shape": pixel_shape,
        **audit,
    })
    if keep_decoded_input:
        info["decoded_input"] = session.tokenizer.decode(ids_list, skip_special_tokens=False)
    return info


def open_image(rel_path: str, expected_sha: str):
    from PIL import Image

    path = PKG / rel_path
    if sha256_file(path) != expected_sha:
        raise RuntimeError(f"image hash drift: {rel_path}")
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
