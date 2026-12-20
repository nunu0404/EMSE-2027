#!/usr/bin/env python3
"""Run RQ0 pairwise LLM/VLM judges on fixed pair sets with strict swap."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


PROMPTS = {
    "A": (
        "You are comparing two {language} code snippets for readability.\n\n"
        "Choose which snippet is easier for a developer to read and understand.\n\n"
        "Return exactly one line:\n"
        "FINAL_VERDICT: A\n"
        "or\n"
        "FINAL_VERDICT: B"
    ),
    "B": (
        "You are comparing two {language} code snippets by readability only.\n\n"
        "Readability means how easily a developer can understand the local structure and intent of the code.\n\n"
        "Consider:\n"
        "1. Visual clarity: indentation consistency, spacing, line breaks, density.\n"
        "2. Structural readability: block separation and control-flow traceability.\n"
        "3. Information efficiency: naming clarity and local comprehensibility when text is legible.\n\n"
        "Ignore functional correctness unless the code is locally corrupted or uninterpretable.\n\n"
        "Return exactly one line:\n"
        "FINAL_VERDICT: A\n"
        "or\n"
        "FINAL_VERDICT: B"
    ),
    "C": (
        "You are an experienced software developer reviewing two {language} code snippets.\n\n"
        "Your task is to decide which snippet would be easier to read during code review or maintenance.\n\n"
        "Prefer the snippet with clearer structure, cleaner formatting, easier control-flow tracing, and more understandable local intent.\n\n"
        "Do not reward visual polish alone if the code becomes harder to understand.\n\n"
        "Return exactly one line:\n"
        "FINAL_VERDICT: A\n"
        "or\n"
        "FINAL_VERDICT: B"
    ),
    "V": (
        "You are comparing two rendered images of {language} code.\n\n"
        "The underlying code may be identical or nearly identical. Your task is NOT to judge functionality, correctness, algorithm quality, or semantic meaning.\n\n"
        "Judge only the visual readability of the rendered code image:\n"
        "- Which image is easier to visually read?\n"
        "- Which image has clearer layout, spacing, indentation, wrapping, contrast, and overall legibility?\n"
        "- Ignore whether the code does the same thing.\n"
        "- Do not choose based on position.\n"
        "- Choose the image that would be easier for a human developer to read on screen.\n\n"
        "You must output exactly one line:\n"
        "FINAL_VERDICT: A\n"
        "or\n"
        "FINAL_VERDICT: B"
    ),
    "S": (
        "You are comparing two {language} code snippets.\n\n"
        "Choose which code snippet is more readable to a human developer.\n\n"
        "Consider:\n"
        "- clarity of structure\n"
        "- naming and organization\n"
        "- ease of understanding\n"
        "- visual readability of the rendered code\n\n"
        "Do not explain.\n\n"
        "You must answer with exactly one character:\n"
        "A\n"
        "or\n"
        "B\n\n"
        "Answer:"
    ),
    "W": (
        "You are comparing two rendered images of {language} code.\n\n"
        "The underlying code may be identical. Judge only which rendered image is visually easier to read.\n\n"
        "Consider:\n"
        "- layout\n"
        "- spacing\n"
        "- indentation\n"
        "- wrapping\n"
        "- contrast\n"
        "- legibility\n\n"
        "Do not judge functionality or correctness.\n"
        "Do not explain.\n\n"
        "You must answer with exactly one character:\n"
        "A\n"
        "or\n"
        "B\n\n"
        "Answer:"
    ),
}


INPUT_PROTOCOLS = {
    "image_only": ("image_only", "original_two_image"),
    "text_plus_image": ("text_plus_image", "original_two_image"),
    "text_only": ("text_only", "text_only"),
    "combined_labeled_image_only": ("image_only", "combined_labeled"),
    "combined_labeled_text_plus_image": ("text_plus_image", "combined_labeled"),
}


def set_global_seed(seed: int | None) -> None:
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def patch_transformers_vision2seq_alias() -> None:
    # The archived engine was written against a transformers release that exposed
    # AutoModelForVision2Seq. Current local transformers exposes the replacement
    # AutoModelForImageTextToText instead. Patch the alias before executing the
    # archived module so its import guard remains usable without editing it.
    import transformers

    if not hasattr(transformers, "AutoModelForVision2Seq") and hasattr(transformers, "AutoModelForImageTextToText"):
        transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText


def load_legacy_engine(repo_root: Path):
    patch_transformers_vision2seq_alias()
    path = repo_root / "ase-2026-v1/evaluation/readability_elo_experiment.py"
    spec = importlib.util.spec_from_loader("legacy_readability_elo_experiment", loader=None)
    if spec is None:
        raise RuntimeError(f"Unable to create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    source = path.read_text(encoding="utf-8")
    source = source.replace("AutoModelForVision2Seq", "AutoModelForImageTextToText")
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def parse_choice_local(text: str) -> str | None:
    cleaned = (text or "").strip()
    upper = cleaned.upper()
    matches = list(re.finditer(r"FINAL[_\s-]*VERDICT\s*[:=]\s*(A|B|TIE)\b", upper))
    if matches:
        value = matches[-1].group(1).upper()
        return value
    if "\n" not in cleaned:
        value = cleaned.strip().strip("`").strip().strip("\"'").strip()
        value = re.sub(r"[.!:;]+$", "", value).strip().upper()
        if value in ("A", "B", "TIE"):
            return value
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if lines:
        value = lines[-1].strip().strip("`").strip().strip("\"'").strip()
        value = re.sub(r"[.!:;]+$", "", value).strip().upper()
        if value in ("A", "B", "TIE"):
            return value
    return None


def open_rgb(path: str):
    with Image.open(path) as image:
        return image.convert("RGB").copy()


class DirectQwenVLJudge:
    def __init__(self, model_id: str, device_map: str, dtype: str, max_new_tokens: int, temperature: float, top_p: float):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        has_accelerate = True
        try:
            import accelerate  # noqa: F401
        except Exception:
            has_accelerate = False
        load_kwargs = {"dtype": torch_dtype, "trust_remote_code": True}
        if has_accelerate and device_map:
            load_kwargs["device_map"] = device_map
        try:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            load_kwargs.pop("dtype", None)
            load_kwargs["torch_dtype"] = torch_dtype
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
        if not has_accelerate:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(device)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.last_generation_stats: dict[str, Any] = {}

    def generate(self, prompt: str, image_a=None, image_b=None) -> str:
        import torch

        content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
        images = []
        if image_a is not None:
            content.extend([{"type": "text", "text": "Code A image:"}, {"type": "image", "image": image_a}])
            images.append(image_a)
        if image_b is not None:
            content.extend([{"type": "text", "text": "Code B image:"}, {"type": "image", "image": image_b}])
            images.append(image_b)
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images if images else None, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is None or str(device) == "meta":
            device = next(self.model.parameters()).device
        inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        do_sample = self.temperature > 0
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None,
            )
        generated = outputs[:, inputs["input_ids"].shape[1]:]
        token_ids = generated[0].tolist()
        eos_ids = self.model.generation_config.eos_token_id
        if eos_ids is None:
            eos_set: set[int] = set()
        elif isinstance(eos_ids, (list, tuple, set)):
            eos_set = {int(value) for value in eos_ids}
        else:
            eos_set = {int(eos_ids)}
        self.last_generation_stats = {
            "generated_token_count": len(token_ids),
            "reached_max_new_tokens": len(token_ids) >= self.max_new_tokens,
            "eos_observed": bool(token_ids and token_ids[-1] in eos_set),
            "token_count_method": "generated_token_ids",
        }
        return self.processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


class DirectInternVLJudge:
    def __init__(self, model_id: str, dtype: str, max_new_tokens: int, temperature: float, top_p: float):
        import torch
        import torch.nn as nn
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        dtype_map = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(dtype, torch.bfloat16)
        if not hasattr(nn.Module, "all_tied_weights_keys"):
            nn.Module.all_tied_weights_keys = {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
        self.image_processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
        try:
            self.model = AutoModel.from_pretrained(
                model_id,
                dtype=self.torch_dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            self.model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=self.torch_dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.eval().to(device)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.last_generation_stats: dict[str, Any] = {}

    def generate(self, prompt: str, image_a=None, image_b=None) -> str:
        import torch

        images = []
        question = prompt
        if image_a is not None:
            images.append(image_a)
            question += "\n\nImage-1: <image>"
        if image_b is not None:
            images.append(image_b)
            question += "\nImage-2: <image>"
        pixel_values = None
        num_patches_list = None
        if images:
            proc = self.image_processor(images=images, return_tensors="pt")
            pixel_values = proc["pixel_values"].to(self.device, dtype=self.torch_dtype)
            num_patches_list = [1] * int(pixel_values.shape[0])
        generation_config = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            generation_config["temperature"] = self.temperature
            generation_config["top_p"] = self.top_p
        with torch.no_grad():
            try:
                response = self.model.chat(
                    self.tokenizer,
                    pixel_values,
                    question,
                    generation_config,
                    num_patches_list=num_patches_list,
                    history=None,
                    return_history=False,
                )
            except TypeError:
                response = self.model.chat(
                    self.tokenizer,
                    pixel_values,
                    question,
                    generation_config,
                    history=None,
                    return_history=False,
                )
        if isinstance(response, tuple):
            response = response[0]
        text = str(response).strip()
        decoded_token_count = len(self.tokenizer.encode(text, add_special_tokens=False))
        self.last_generation_stats = {
            "generated_token_count": decoded_token_count,
            "reached_max_new_tokens": decoded_token_count >= self.max_new_tokens,
            "eos_observed": None,
            "token_count_method": "retokenized_decoded_text",
        }
        return text


def json_dump_line(handle, obj: dict[str, Any]) -> None:
    handle.write(json.dumps(obj, ensure_ascii=True) + "\n")
    handle.flush()


def nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        )
    except Exception as exc:
        return f"nvidia-smi failed: {type(exc).__name__}: {exc}"


def map_choice(choice: str | None, swapped: bool, snippet_i: str, snippet_j: str) -> str | None:
    if choice == "A":
        return snippet_j if swapped else snippet_i
    if choice == "B":
        return snippet_i if swapped else snippet_j
    return None


def normalize_language(value: object) -> tuple[str, str]:
    language = str(value or "").strip().lower()
    display_names = {"java": "Java", "python": "Python", "cuda": "CUDA"}
    if language not in display_names:
        raise ValueError(f"Unsupported or missing language: {value!r}")
    return language, display_names[language]


def build_prompt(
    prompt_variant: str,
    code_a: str | None,
    code_b: str | None,
    include_text: bool,
    language: object,
) -> str:
    fence_language, display_language = normalize_language(language)
    prompt = PROMPTS[prompt_variant].format(language=display_language)
    if include_text:
        code = (
            f"Code A:\n```{fence_language}\n" + (code_a or "")
            + f"\n```\n\nCode B:\n```{fence_language}\n" + (code_b or "") + "\n```"
        )
        prompt = code + "\n\n" + prompt if prompt_variant == "S" else prompt + "\n\n" + code
    return prompt


def run_one_direction(
    engine,
    model_kind: str,
    judge,
    input_setting: str,
    prompt_variant: str,
    item_a: pd.Series,
    item_b: pd.Series,
    language: object,
    combined_image_path: str | None = None,
) -> tuple[str | None, str, dict[str, Any]]:
    include_text = input_setting in ("text_only", "text_plus_image", "combined_labeled_text_plus_image")
    include_images = input_setting in ("image_only", "text_plus_image", "combined_labeled_image_only", "combined_labeled_text_plus_image")
    prompt = build_prompt(prompt_variant, item_a["raw_code"], item_b["raw_code"], include_text, language)
    if input_setting.startswith("combined_labeled") and prompt_variant not in {"V", "S", "W"}:
        prompt += "\n\nThe provided image is a single combined canvas. It contains two panels explicitly labeled Code A and Code B."
    if isinstance(judge, (DirectQwenVLJudge, DirectInternVLJudge)):
        if combined_image_path:
            image_a = open_rgb(combined_image_path) if include_images else None
            image_b = None
        else:
            image_a = open_rgb(item_a["image_path"]) if include_images else None
            image_b = open_rgb(item_b["image_path"]) if include_images else None
        raw = judge.generate(prompt, image_a=image_a, image_b=image_b)
        choice = parse_choice_local(raw)
        if choice == "TIE":
            choice = None
        return choice, raw, dict(getattr(judge, "last_generation_stats", {}))
    if model_kind == "text_llm":
        raw = judge.generate(prompt)
    else:
        if combined_image_path:
            image_a = engine.open_image(combined_image_path) if include_images else None
            image_b = None
        else:
            image_a = engine.open_image(item_a["image_path"]) if include_images else None
            image_b = engine.open_image(item_b["image_path"]) if include_images else None
        messages, images = engine.build_mm_messages(prompt, image_a=image_a, image_b=image_b, label_images=True)
        raw = judge.generate(messages, images)
    choice = engine.parse_choice(raw)
    if choice == "TIE":
        choice = None
    return choice, raw, {}


def existing_completed_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            keys.add(str(obj.get("run_pair_key", "")))
    return keys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-kind", choices=["vlm", "text_llm"], default="vlm")
    parser.add_argument(
        "--input-setting",
        choices=["image_only", "text_plus_image", "text_only", "combined_labeled_image_only", "combined_labeled_text_plus_image"],
        required=True,
    )
    parser.add_argument("--prompt-variant", choices=["A", "B", "C", "V", "S", "W"], default="A")
    parser.add_argument("--pairs", default="experiments/rq0_viability/data/pairs/compact_pooled_seed42_fold0_pairs.csv")
    parser.add_argument("--dataset", default="experiments/rq0_viability/data/processed/pooled_313_processed.csv")
    parser.add_argument("--render-metadata", default="experiments/rq0_viability/outputs/render_metadata/default_render_metadata.csv")
    parser.add_argument("--combined-render-metadata", default="experiments/rq0_viability/outputs/render_metadata/combined_labeled_compact_metadata.csv")
    parser.add_argument("--output-dir", default="experiments/rq0_viability/outputs/smoke")
    parser.add_argument("--limit-pairs", type=int, default=20)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dtype", default="bf16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--mm-loader", default="auto_strict")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run-name", default=None, help="Optional exact output stem for this run")
    parser.add_argument("--validate-only", action="store_true", help="Validate all inputs without loading a model")
    parser.add_argument("--repo-root", default=".")
    args = parser.parse_args()

    set_global_seed(args.seed)
    repo_root = Path(args.repo_root).resolve()
    use_direct_qwen = args.model_kind == "vlm" and "qwen2.5-vl" in args.model.lower()
    use_direct_internvl = args.model_kind == "vlm" and "internvl" in args.model.lower()
    engine = None if (use_direct_qwen or use_direct_internvl) else load_legacy_engine(repo_root)
    out_dir = repo_root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = args.model.replace("/", "__")
    run_name = args.run_name or f"{safe_model}__{args.input_setting}__prompt{args.prompt_variant}"
    if args.run_name is None and args.seed is not None:
        run_name += f"__seed{args.seed}"
    raw_path = out_dir / f"{run_name}.jsonl"
    metrics_path = out_dir / f"{run_name}.metrics.json"
    manifest_path = out_dir / f"{run_name}.manifest.json"

    dataset = pd.read_csv(repo_root / args.dataset)
    metadata = pd.read_csv(repo_root / args.render_metadata)
    items = dataset.merge(metadata[["rq0_id", "image_path", "image_width", "image_height", "num_lines"]], on="rq0_id", how="left")
    required_item_columns = {"rq0_id", "raw_code", "language", "image_path"}
    missing_item_columns = required_item_columns.difference(items.columns)
    if missing_item_columns:
        raise ValueError(f"Dataset/render metadata missing columns: {sorted(missing_item_columns)}")
    if items["rq0_id"].duplicated().any():
        raise ValueError("Dataset/render metadata produced duplicate rq0_id rows")
    if items["image_path"].isna().any():
        missing_ids = items.loc[items["image_path"].isna(), "rq0_id"].astype(str).tolist()[:10]
        raise ValueError(f"Missing render metadata for snippets: {missing_ids}")
    by_id = items.set_index("rq0_id")
    pairs = pd.read_csv(repo_root / args.pairs).head(args.limit_pairs).copy()
    required_pair_columns = {"pair_id", "snippet_i", "snippet_j", "difficulty", "human_preference"}
    missing_pair_columns = required_pair_columns.difference(pairs.columns)
    if missing_pair_columns:
        raise ValueError(f"Pair file missing columns: {sorted(missing_pair_columns)}")
    unknown_ids = (set(pairs["snippet_i"]) | set(pairs["snippet_j"])).difference(by_id.index)
    if unknown_ids:
        raise ValueError(f"Pair file references unknown snippets: {sorted(unknown_ids)[:10]}")
    pair_languages: list[str] = []
    for pair in pairs.itertuples(index=False):
        language_i = normalize_language(by_id.loc[pair.snippet_i, "language"])[0]
        language_j = normalize_language(by_id.loc[pair.snippet_j, "language"])[0]
        if language_i != language_j:
            raise ValueError(f"Cross-language pair is not allowed: {pair.pair_id} ({language_i}, {language_j})")
        declared_language = getattr(pair, "language", language_i)
        if normalize_language(declared_language)[0] != language_i:
            raise ValueError(
                f"Pair language mismatch: {pair.pair_id} declares {declared_language!r}, snippets are {language_i!r}"
            )
        pair_languages.append(language_i)
    combined_lookup: dict[tuple[str, str], str] = {}
    if args.input_setting.startswith("combined_labeled"):
        combined_meta_path = repo_root / args.combined_render_metadata
        if not combined_meta_path.exists():
            raise FileNotFoundError(f"Missing combined render metadata: {combined_meta_path}")
        combined_meta = pd.read_csv(combined_meta_path)
        if combined_meta.duplicated(["pair_id", "order"]).any():
            raise ValueError("Combined render metadata contains duplicate pair/order rows")
        combined_lookup = {
            (str(row["pair_id"]), str(row["order"])): str(row["image_path"])
            for _, row in combined_meta.iterrows()
        }
    if args.max_pairs is not None:
        pairs = pairs.head(args.max_pairs).copy()
        pair_languages = pair_languages[: len(pairs)]
    modality, packaging = INPUT_PROTOCOLS[args.input_setting]

    pair_ids = set(pairs["pair_id"].astype(str))
    for pair in pairs.itertuples(index=False):
        if pair.snippet_i == pair.snippet_j:
            raise ValueError(f"Self-pair is not allowed: {pair.pair_id}")
        if pair.human_preference not in {pair.snippet_i, pair.snippet_j}:
            raise ValueError(f"Invalid human preference: {pair.pair_id}")
        item_i = by_id.loc[pair.snippet_i]
        item_j = by_id.loc[pair.snippet_j]
        for image_path in (item_i["image_path"], item_j["image_path"]):
            if not Path(str(image_path)).is_file():
                raise FileNotFoundError(f"Missing individual render for {pair.pair_id}: {image_path}")
        if "exact_code_hash" in by_id.columns and item_i["exact_code_hash"] == item_j["exact_code_hash"]:
            raise ValueError(f"Same-source direct pair is not allowed: {pair.pair_id}")
        if args.input_setting.startswith("combined_labeled"):
            for order in ("AB", "BA"):
                image_path = combined_lookup.get((str(pair.pair_id), order))
                if not image_path:
                    raise ValueError(f"Missing combined render metadata: {pair.pair_id}/{order}")
                if not Path(image_path).is_file():
                    raise FileNotFoundError(f"Missing combined render file: {image_path}")
    if args.input_setting.startswith("combined_labeled"):
        extra_keys = set(combined_lookup).difference({(pair_id, order) for pair_id in pair_ids for order in ("AB", "BA")})
    else:
        extra_keys = set()

    if args.validate_only:
        validation = {
            "status": "valid",
            "model_loaded": False,
            "pairs": int(len(pairs)),
            "snippets_referenced": int(len(set(pairs["snippet_i"]) | set(pairs["snippet_j"]))),
            "languages": sorted(set(pair_languages)),
            "input_setting": args.input_setting,
            "individual_render_references_checked": int(2 * len(pairs)),
            "combined_render_references_checked": int(2 * len(pairs)) if combined_lookup else 0,
            "extra_combined_metadata_rows": int(len(extra_keys)),
        }
        print(json.dumps(validation, indent=2), flush=True)
        return 0

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_kind": args.model_kind,
        "input_setting": args.input_setting,
        "modality": modality,
        "packaging": packaging,
        "prompt_variant": args.prompt_variant,
        "languages": sorted(set(pair_languages)),
        "pairs": str((repo_root / args.pairs).resolve()),
        "limit_pairs": args.limit_pairs,
        "max_pairs": args.max_pairs,
        "resume": args.resume,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "nvidia_smi_before": nvidia_smi(),
        "dtype": args.dtype,
        "device_map": args.device_map,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "outputs": {"raw": str(raw_path), "metrics": str(metrics_path)},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    patch_transformers_vision2seq_alias()
    if use_direct_qwen:
        judge = DirectQwenVLJudge(
            model_id=args.model,
            device_map=args.device_map,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    elif use_direct_internvl:
        judge = DirectInternVLJudge(
            model_id=args.model,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    elif args.model_kind == "text_llm":
        judge = engine.TextJudge(
            model_id=args.model,
            device_map=args.device_map,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        judge = engine.MultiModalJudge(
            model_id=args.model,
            device_map=args.device_map,
            dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            mm_loader=args.mm_loader,
        )

    completed = existing_completed_keys(raw_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    parse_failures = 0
    valid = 0
    correct = 0
    total = 0
    with raw_path.open(mode, encoding="utf-8") as handle:
        for idx, pair in pairs.iterrows():
            seed_key = "seedNone" if args.seed is None else f"seed{args.seed}"
            run_pair_key = f"{pair['pair_id']}__{args.model}__{args.input_setting}__{args.prompt_variant}__{seed_key}"
            if run_pair_key in completed:
                continue
            item_i = by_id.loc[pair["snippet_i"]]
            item_j = by_id.loc[pair["snippet_j"]]
            pair_language = normalize_language(item_i["language"])[0]
            combined_ab = combined_lookup.get((str(pair["pair_id"]), "AB"))
            combined_ba = combined_lookup.get((str(pair["pair_id"]), "BA"))
            choice_ab, raw_ab, generation_ab = run_one_direction(
                engine,
                args.model_kind,
                judge,
                args.input_setting,
                args.prompt_variant,
                item_i,
                item_j,
                language=pair_language,
                combined_image_path=combined_ab,
            )
            choice_ba, raw_ba, generation_ba = run_one_direction(
                engine,
                args.model_kind,
                judge,
                args.input_setting,
                args.prompt_variant,
                item_j,
                item_i,
                language=pair_language,
                combined_image_path=combined_ba,
            )
            pref_ab = map_choice(choice_ab, swapped=False, snippet_i=pair["snippet_i"], snippet_j=pair["snippet_j"])
            pref_ba = map_choice(choice_ba, swapped=True, snippet_i=pair["snippet_i"], snippet_j=pair["snippet_j"])
            parse_fail = int(choice_ab is None) + int(choice_ba is None)
            is_valid = pref_ab is not None and pref_ba is not None and pref_ab == pref_ba
            model_pref = pref_ab if is_valid else None
            is_correct = bool(is_valid and model_pref == pair["human_preference"])
            total += 1
            parse_failures += parse_fail
            valid += int(is_valid)
            correct += int(is_correct)
            json_dump_line(
                handle,
                {
                    "run_pair_key": run_pair_key,
                    "pair_id": pair["pair_id"],
                    "snippet_i": pair["snippet_i"],
                    "snippet_j": pair["snippet_j"],
                    "dataset_name_i": pair.get("dataset_name_i", pair.get("dataset_i")),
                    "dataset_name_j": pair.get("dataset_name_j", pair.get("dataset_j")),
                    "difficulty": pair["difficulty"],
                    "language": pair_language,
                    "human_score_i": pair.get("human_score_i_z", pair.get("z_i", pair.get("human_score_i"))),
                    "human_score_j": pair.get("human_score_j_z", pair.get("z_j", pair.get("human_score_j"))),
                    "human_score_i_z": pair.get("human_score_i_z", pair.get("z_i")),
                    "human_score_j_z": pair.get("human_score_j_z", pair.get("z_j")),
                    "human_preference": pair["human_preference"],
                    "model_name": args.model,
                    "model_kind": args.model_kind,
                    "input_setting": args.input_setting,
                    "modality": modality,
                    "packaging": packaging,
                    "prompt_variant": args.prompt_variant,
                    "seed": args.seed,
                    "order_ab_output": raw_ab,
                    "order_ba_output": raw_ba,
                    "order_ab_generation": generation_ab,
                    "order_ba_generation": generation_ba,
                    "parsed_ab": choice_ab,
                    "parsed_ba": choice_ba,
                    "preference_ab": pref_ab,
                    "preference_ba": pref_ba,
                    "is_valid_strict_swap": is_valid,
                    "model_preference": model_pref,
                    "is_correct": is_correct,
                    "parse_failures": parse_fail,
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(f"[{idx + 1}/{len(pairs)}] valid={valid} correct={correct} parse_failures={parse_failures}", flush=True)

    rows = []
    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    df = pd.DataFrame(rows)
    if len(df):
        valid_df = df[df["is_valid_strict_swap"] == True]
        metrics = {
            "model": args.model,
            "model_kind": args.model_kind,
            "input_setting": args.input_setting,
            "prompt_variant": args.prompt_variant,
            "seed": args.seed,
            "all_pairs": int(len(df)),
            "valid_pairs": int(len(valid_df)),
            "correct_pairs": int(valid_df["is_correct"].sum()) if len(valid_df) else 0,
            "accuracy_on_valid_pairs": float(valid_df["is_correct"].mean()) if len(valid_df) else None,
            "effective_accuracy": float(valid_df["is_correct"].sum() / len(df)) if len(df) else None,
            "strict_swap_error_rate": float((~df["is_valid_strict_swap"]).mean()),
            "parse_failure_rate": float(df["parse_failures"].sum() / (2 * len(df))),
            "nvidia_smi_after": nvidia_smi(),
        }
    else:
        metrics = {"all_pairs": 0}
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
