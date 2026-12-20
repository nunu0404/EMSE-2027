"""E13 shared pieces: model table, request builders, parsers. Pure functions, no network."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import base64
import hashlib
import json
import re
from pathlib import Path

PKG = Path(_REPRO_ROOT + "/original_archive")

# Fixed settings, identical for all three models (protocol section "Settings")
EFFORT = "low"            # lowest effort level accepted by all three models with reasoning on
MAX_OUTPUT_TOKENS = 16000  # same cap for all three (includes thinking / reasoning tokens)
OPENAI_IMAGE_DETAIL = "high"

MODELS = {
    # key: provider, model id, USD per 1M input / output tokens (list prices, standard API, 2026-12-19)
    "opus55": {"provider": "anthropic", "model": "claude-opus-5-5", "usd_in": 4.00, "usd_out": 20.00},
    "haiku55": {"provider": "anthropic", "model": "claude-haiku-5-5", "usd_in": 0.10, "usd_out": 0.50},
    "sol62": {"provider": "openai", "model": "gpt-6.2-sol", "usd_in": 2.00, "usd_out": 10.00},
}

STRICT = {"FINAL_VERDICT: A": "A", "FINAL_VERDICT: B": "B"}
_LENIENT_RE = re.compile(r"FINAL[_\s-]*VERDICT\s*[:=]\s*(A|B|TIE)\b")


def strict_choice(text):
    """The open-model runner's strict parser (E2_E6/common/core.py): the whole stripped output must be
    exactly 'FINAL_VERDICT: A' or 'FINAL_VERDICT: B'."""
    return STRICT.get((text or "").strip())


def lenient_choice(text):
    """The archived parser (experiments/rq0_viability/scripts/run_judge_pairs.py: parse_choice_local, also used by
    the archived GPT runner): last FINAL_VERDICT match, else a bare single-line letter, else a bare letter on the last
    non-empty line. TIE counts as no verdict."""
    cleaned = (text or "").strip()
    upper = cleaned.upper()
    matches = list(_LENIENT_RE.finditer(upper))
    if matches:
        v = matches[-1].group(1).upper()
        return v if v in ("A", "B") else None
    if "\n" not in cleaned:
        v = cleaned.strip().strip("`").strip().strip("\"'").strip()
        v = re.sub(r"[.!:;]+$", "", v).strip().upper()
        if v in ("A", "B"):
            return v
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        v = lines[-1].strip().strip("`").strip().strip("\"'").strip()
        v = re.sub(r"[.!:;]+$", "", v).strip().upper()
        if v in ("A", "B"):
            return v
    return None


def chosen_snippet(letter, meta):
    """Map a letter to the snippet printed after that letter (never by position)."""
    if letter not in ("A", "B"):
        return None
    return meta["first"] if letter == meta["first_label"] else meta["second"]


def read_image_b64(block) -> str:
    data = (PKG / block["path"]).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != block["sha256"]:
        raise RuntimeError(f"image hash mismatch {block['path']}: {got}")
    return base64.standard_b64encode(data).decode("ascii")


def anthropic_request(model_id: str, content: list[dict]) -> dict:
    parts = []
    for b in content:
        if b["type"] == "text":
            parts.append({"type": "text", "text": b["text"]})
        elif b["type"] == "image":
            parts.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                      "data": read_image_b64(b)}})
        else:
            raise ValueError(b["type"])
    # no system prompt, no temperature/top_p/top_k, no fallbacks, no tools
    return {"model": model_id, "max_tokens": MAX_OUTPUT_TOKENS,
            "thinking": {"type": "adaptive"}, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": parts}]}


def openai_request(model_id: str, content: list[dict]) -> dict:
    parts = []
    for b in content:
        if b["type"] == "text":
            parts.append({"type": "input_text", "text": b["text"]})
        elif b["type"] == "image":
            parts.append({"type": "input_image", "image_url": "data:image/png;base64," + read_image_b64(b),
                          "detail": OPENAI_IMAGE_DETAIL})
        else:
            raise ValueError(b["type"])
    # no instructions/system prompt, no temperature/top_p, responses not stored
    return {"model": model_id, "input": [{"role": "user", "content": parts}],
            "reasoning": {"effort": EFFORT}, "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False}


def build_request(model_key: str, content: list[dict]) -> dict:
    m = MODELS[model_key]
    if m["provider"] == "anthropic":
        return anthropic_request(m["model"], content)
    return openai_request(m["model"], content)


def request_fingerprint(req: dict) -> str:
    """sha256 of the request with every base64 payload replaced by the sha256 of its bytes."""
    def strip(o):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k == "data" and isinstance(v, str) and len(v) > 200:
                    out[k] = "sha256:" + hashlib.sha256(base64.standard_b64decode(v)).hexdigest()
                elif k == "image_url" and isinstance(v, str) and v.startswith("data:"):
                    out[k] = "sha256:" + hashlib.sha256(base64.standard_b64decode(v.split(",", 1)[1])).hexdigest()
                else:
                    out[k] = strip(v)
            return out
        if isinstance(o, list):
            return [strip(x) for x in o]
        return o
    return hashlib.sha256(json.dumps(strip(req), sort_keys=True).encode()).hexdigest()


def cost_usd(model_key: str, usage: dict) -> float:
    m = MODELS[model_key]
    tin = usage.get("input_tokens") or 0
    tout = usage.get("output_tokens") or 0
    return tin / 1e6 * m["usd_in"] + tout / 1e6 * m["usd_out"]
