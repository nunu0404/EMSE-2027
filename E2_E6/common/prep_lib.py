"""CPU-side helpers for building calls files (no scoring information is read)."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../.."))  # package root
import csv, hashlib, json, sys
from pathlib import Path

EXP = Path(_REPRO_ROOT + "")
PKG = EXP / "original_archive"
P0_PATH = PKG / "config/prompts/prompt_B_readability_judge.txt"
P0_SHA = "1eb486ba7a7f1908b4279446aec106117fd209d410f7309ca2c5a64bcb978ae1"
SNIPPETS = PKG / "data/snippets/snippets_552_with_human_ratings.csv"
SPLIT_MARK = "Return exactly one line:"
FENCE = "```"
csv.field_size_limit(10**9)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def p0_template() -> str:
    assert sha256_file(P0_PATH) == P0_SHA, "P0 drift"
    return P0_PATH.read_text(encoding="utf-8").rstrip("\n")


def load_codes() -> dict:
    """Only rq0_id and raw_code are kept; rating columns are dropped immediately."""
    with open(SNIPPETS, encoding="utf-8-sig", newline="") as f:
        codes = {r["rq0_id"]: r["raw_code"] for r in csv.DictReader(f)}
    assert len(codes) == 552
    return codes


def inventory(folder: Path) -> dict:
    out = {}
    for line in (folder / "inputs.sha256").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        out[rel] = digest
    return out


def fenced(code: str) -> str:
    assert FENCE not in code, "fence collision"
    return FENCE + "\n" + (code if code.endswith("\n") else code + "\n") + FENCE


def write_jsonl(path: Path, rows: list) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    return sha256_file(path)
