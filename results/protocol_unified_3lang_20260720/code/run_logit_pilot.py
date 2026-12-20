#!/usr/bin/env python3
"""Run the preregistered 100-call verdict-logit integrity pilot."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/protocol_unified_3lang_20260720"
RUNNER_PATH = ROOT / "experiments/rq0_viability/scripts/run_judge_pairs.py"
VERDICT_RE = re.compile(r"FINAL[_\s-]*VERDICT\s*[:=]\s*(A|B)\b", re.IGNORECASE)


def load_runner():
    spec = importlib.util.spec_from_file_location("rq0_standard_runner", RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {RUNNER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def select_pilot_pairs() -> pd.DataFrame:
    pairs = pd.read_csv(OUT / "data/ab_pairs_seed42.csv")
    allocation = {"java": 9, "python": 8, "cuda": 8}
    selected = []
    for language_index, (language, count) in enumerate(allocation.items()):
        pool = pairs[pairs.language.eq(language)].sort_values(["difficulty", "protocol_pair_id"]).reset_index(drop=True)
        # Evenly span the complete selected set instead of taking its first rows.
        positions = np.linspace(0, len(pool) - 1, count, dtype=int)
        selected.append(pool.iloc[positions])
    result = pd.concat(selected, ignore_index=True)
    if len(result) != 25 or result.protocol_pair_id.nunique() != 25:
        raise ValueError("pilot selection must contain 25 unique pairs")
    return result


def load_items() -> pd.DataFrame:
    snippets = pd.read_csv(OUT / "data/render_snippets.csv")
    metadata = pd.read_csv(OUT / "rendered/metadata/grid_render_metadata.csv")
    baseline = metadata[metadata.condition.eq("monokai_dark__fs20__wrap60__lnon")][["rq0_id", "image_path"]]
    items = snippets.merge(baseline, on="rq0_id", how="left", validate="one_to_one")
    if items.image_path.isna().any():
        raise ValueError("baseline render is missing")
    return items.set_index("rq0_id")


def token_family(tokenizer, emitted_token_id: int) -> tuple[int, int, str]:
    candidates = {
        "space_prefixed": (
            tokenizer.encode(" A", add_special_tokens=False),
            tokenizer.encode(" B", add_special_tokens=False),
        ),
        "unprefixed": (
            tokenizer.encode("A", add_special_tokens=False),
            tokenizer.encode("B", add_special_tokens=False),
        ),
    }
    for family, (a_ids, b_ids) in candidates.items():
        if len(a_ids) == len(b_ids) == 1 and emitted_token_id in {a_ids[0], b_ids[0]}:
            return int(a_ids[0]), int(b_ids[0]), family
    raise ValueError(f"verdict token {emitted_token_id} is not a single-token A/B candidate: {candidates}")


def extract_logits(tokenizer, token_ids: list[int], scores: list[Any]) -> dict[str, Any]:
    if len(token_ids) != len(scores):
        raise ValueError(f"token/score length mismatch: {len(token_ids)} vs {len(scores)}")
    verdict_index = None
    parsed = None
    decoded = ""
    for index in range(len(token_ids)):
        decoded = tokenizer.decode(token_ids[: index + 1], skip_special_tokens=True)
        match = VERDICT_RE.search(decoded)
        if match:
            verdict_index = index
            parsed = match.group(1).upper()
            break
    if verdict_index is None or parsed is None:
        return {
            "parsed_choice": None,
            "verdict_token_index": None,
            "verdict_token_id": None,
            "token_family": None,
            "token_id_A": None,
            "token_id_B": None,
            "logit_A": None,
            "logit_B": None,
            "margin": None,
            "logit_argmax_choice": None,
            "argmax_matches_parsed": False,
        }
    emitted = int(token_ids[verdict_index])
    token_a, token_b, family = token_family(tokenizer, emitted)
    logits = scores[verdict_index][0]
    logit_a = float(logits[token_a].float().item())
    logit_b = float(logits[token_b].float().item())
    # torch.argmax([logit_A, logit_B]) deterministically returns index 0 on a tie.
    # Preserve the tie flag so downstream margin analyses do not hide this case.
    is_tie = logit_a == logit_b
    argmax_choice = "A" if logit_a >= logit_b else "B"
    return {
        "parsed_choice": parsed,
        "verdict_token_index": verdict_index,
        "verdict_token_id": emitted,
        "token_family": family,
        "token_id_A": token_a,
        "token_id_B": token_b,
        "logit_A": logit_a,
        "logit_B": logit_b,
        "margin": logit_a - logit_b,
        "logit_tie": is_tie,
        "logit_argmax_choice": argmax_choice,
        "argmax_matches_parsed": argmax_choice == parsed,
    }


def candidate_token_ids(tokenizer) -> list[int]:
    values = []
    for text in (" A", " B", "A", "B"):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"A/B candidate is not one token: {text!r} -> {ids}")
        values.append(int(ids[0]))
    return list(dict.fromkeys(values))


def capture_lm_head_scores(model, tokenizer):
    """Observe next-token A/B logits without changing the generation API path."""
    ids = candidate_token_ids(tokenizer)
    captured: list[dict[int, float]] = []
    language_model = getattr(model, "language_model", None)
    lm_head = getattr(model, "lm_head", None) or getattr(language_model, "lm_head", None)
    if lm_head is None:
        raise AttributeError("could not locate model LM head for read-only logit hook")

    def hook(_module, _inputs, output):
        logits = output[0] if isinstance(output, tuple) else output
        values = logits[0, -1, ids].detach().float().cpu().tolist()
        captured.append({token_id: float(value) for token_id, value in zip(ids, values)})

    return lm_head.register_forward_hook(hook), captured


def extract_hook_logits(tokenizer, token_ids: list[int], captured: list[dict[int, float]]) -> dict[str, Any]:
    if len(captured) < len(token_ids):
        raise ValueError(f"LM-head hook/token length mismatch: {len(captured)} < {len(token_ids)}")
    verdict_index = None
    parsed = None
    for index in range(len(token_ids)):
        decoded = tokenizer.decode(token_ids[: index + 1], skip_special_tokens=True)
        match = VERDICT_RE.search(decoded)
        if match:
            verdict_index = index
            parsed = match.group(1).upper()
            break
    if verdict_index is None or parsed is None:
        result = extract_logits(tokenizer, [], [])
        result["capture_method"] = "lm_head_forward_hook"
        return result
    emitted = int(token_ids[verdict_index])
    token_a, token_b, family = token_family(tokenizer, emitted)
    score = captured[verdict_index]
    logit_a = score[token_a]
    logit_b = score[token_b]
    is_tie = logit_a == logit_b
    argmax_choice = "A" if logit_a >= logit_b else "B"
    return {
        "parsed_choice": parsed,
        "verdict_token_index": verdict_index,
        "verdict_token_id": emitted,
        "token_family": family,
        "token_id_A": token_a,
        "token_id_B": token_b,
        "logit_A": logit_a,
        "logit_B": logit_b,
        "margin": logit_a - logit_b,
        "logit_tie": is_tie,
        "logit_argmax_choice": argmax_choice,
        "argmax_matches_parsed": argmax_choice == parsed,
        "capture_method": "lm_head_forward_hook",
    }


def qwen_generate(judge, prompt: str, image_a: Image.Image, image_b: Image.Image) -> tuple[str, dict[str, Any]]:
    import torch

    content = [
        {"type": "text", "text": prompt},
        {"type": "text", "text": "Code A image:"},
        {"type": "image", "image": image_a},
        {"type": "text", "text": "Code B image:"},
        {"type": "image", "image": image_b},
    ]
    messages = [{"role": "user", "content": content}]
    chat_text = judge.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = judge.processor(text=[chat_text], images=[image_a, image_b], return_tensors="pt")
    device = getattr(judge.model, "device", next(judge.model.parameters()).device)
    inputs = {key: (value.to(device) if hasattr(value, "to") else value) for key, value in inputs.items()}
    hook, captured = capture_lm_head_scores(judge.model, judge.processor.tokenizer)
    try:
        with torch.no_grad():
            output = judge.model.generate(
                **inputs,
                max_new_tokens=judge.max_new_tokens,
                do_sample=False,
            )
    finally:
        hook.remove()
    generated = output[:, inputs["input_ids"].shape[1]:]
    token_ids = generated[0].tolist()
    raw = judge.processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    info = extract_hook_logits(judge.processor.tokenizer, token_ids, captured)
    info.update({"raw_output": raw, "gen_tokens": len(token_ids)})
    return raw, info


def internvl_generate(judge, prompt: str, image_a: Image.Image, image_b: Image.Image) -> tuple[str, dict[str, Any]]:
    import torch

    proc = judge.image_processor(images=[image_a, image_b], return_tensors="pt")
    pixel_values = proc["pixel_values"].to(judge.device, dtype=judge.torch_dtype)
    question = prompt + "\n\nImage-1: <image>\nImage-2: <image>"
    generated_capture: dict[str, Any] = {}
    original_generate = judge.model.generate

    def capture_generate(*args, **kwargs):
        result = original_generate(*args, **kwargs)
        generated_capture["token_ids"] = result[0].tolist()
        return result

    judge.model.generate = capture_generate
    hook, captured_scores = capture_lm_head_scores(judge.model, judge.tokenizer)
    try:
        with torch.no_grad():
            raw = judge.model.chat(
                judge.tokenizer,
                pixel_values,
                question,
                {"max_new_tokens": judge.max_new_tokens, "do_sample": False},
                num_patches_list=[1, 1],
                history=None,
                return_history=False,
            )
    finally:
        hook.remove()
        judge.model.generate = original_generate
    raw = str(raw).strip()
    token_ids = generated_capture["token_ids"]
    info = extract_hook_logits(judge.tokenizer, token_ids, captured_scores)
    info.update({"raw_output": raw, "gen_tokens": len(token_ids)})
    return raw, info


def open_image(relative_path: str) -> Image.Image:
    with Image.open(ROOT / relative_path) as image:
        return image.convert("RGB").copy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["Qwen/Qwen2.5-VL-7B-Instruct", "OpenGVLab/InternVL3-8B"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--output-dir", default="results/protocol_unified_3lang_20260720/ga0")
    args = parser.parse_args()
    runner = load_runner()
    runner.set_global_seed(42)
    pairs = select_pilot_pairs()
    items = load_items()

    if "Qwen" in args.model:
        judge = runner.DirectQwenVLJudge(args.model, args.device_map, "bf16", 24, 0.0, 1.0)
        generate = qwen_generate
    else:
        judge = runner.DirectInternVLJudge(args.model, "bf16", 24, 0.0, 1.0)
        generate = internvl_generate

    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "__")
    raw_path = out_dir / f"{safe_model}__ga0.jsonl"
    rows = []
    with raw_path.open("w", encoding="utf-8") as handle:
        for pair_index, pair in pairs.iterrows():
            item_i = items.loc[pair.snippet_i]
            item_j = items.loc[pair.snippet_j]
            prompt = runner.build_prompt("B", None, None, False, pair.language)
            for order, first, second in [("AB", item_i, item_j), ("BA", item_j, item_i)]:
                _, info = generate(judge, prompt, open_image(first.image_path), open_image(second.image_path))
                row = {
                    "exp": "GA0",
                    "language": pair.language,
                    "condition": "monokai_dark__fs20__wrap60__lnon",
                    "model": args.model,
                    "modality": "image_only",
                    "pair_id": pair.protocol_pair_id,
                    "snippet_first": first.name,
                    "snippet_second": second.name,
                    "gold_side": "first" if pair.human_preference == first.name else "second",
                    "order": order,
                    **info,
                    "seed": 42,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
                handle.flush()
                rows.append(row)
                print(f"[{len(rows)}/50] {pair.language} {order} parsed={info['parsed_choice']} argmax={info['logit_argmax_choice']}", flush=True)

    frame = pd.DataFrame(rows)
    summary = {
        "model": args.model,
        "calls": len(frame),
        "pairs": int(frame.pair_id.nunique()),
        "parse_failures": int(frame.parsed_choice.isna().sum()),
        "argmax_matches": int(frame.argmax_matches_parsed.sum()),
        "argmax_match_rate": float(frame.argmax_matches_parsed.mean()),
        "token_families": frame.token_family.value_counts(dropna=False).to_dict(),
        "gate_pass_model": bool(frame.parsed_choice.notna().all() and frame.argmax_matches_parsed.all()),
    }
    (out_dir / f"{safe_model}__ga0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["gate_pass_model"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
