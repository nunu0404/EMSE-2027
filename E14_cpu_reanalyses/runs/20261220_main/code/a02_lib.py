"""Shared loaders and helpers for E14 A02 (noise floors) and A13 (tie rule).
Reads existing outputs only; nothing outside this run folder is written."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(_REPRO_ROOT + "")
sys.path.insert(0, str(ROOT / "E2_E6/common"))
import stats as S  # noqa: E402  (snippet clusters, pair weights, ci, boot_p, holm; SEED 20261216, B 10,000)

RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
E7R = ROOT / "E7_rq2_fullgrid_gemma4/runs"
E7O = E7R / "20261217_other_models"
E1 = ROOT / "E1_text_vs_image"
LABELS = ROOT / "labels_dorn_corrected"
BASE = "monokai_dark__fs20__wrap80__lnon"
LANGS = ["java", "python", "cuda"]
MODELS = ["qwen", "gemma4", "internvl3_5", "gemma", "qwen3"]
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B",
         "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
RAWDIR = {m: E7O / f"raw_{m}" for m in MODELS}
RAWDIR["qwen3"] = E7R / "20261219_qwen3_24gb/raw"   # E7 protocol Addendum 3
RAW_G4_24GB = E7R / "20261217_main/raw"


def rq2_labels() -> pd.DataFrame:
    """the 2,938 analysed RQ2 pairs (corrected labels)"""
    return pd.read_csv(LABELS / "rq2_pairs_3000_seed42.csv",
                       usecols=["protocol_pair_id", "pair_id", "language", "snippet_i", "snippet_j", "human_preference"])


def queue() -> list[str]:
    return [x.strip() for x in open(E7R / "20261217_main/calls/queue.txt") if x.strip()]


def load_e7_calls(raw_dir: Path, key: str) -> pd.DataFrame:
    """17 condition files of one E7 grid run -> one row per call (same fields as e7b_analyze.load_calls)."""
    rows = []
    for f in queue():
        for x in open(raw_dir / f"{key}__{f}"):
            r = json.loads(x)
            rows.append((r["condition"], r["pair_id"], r["language"], r["order"], r["snippet_first"],
                         r["snippet_second"], r["strict_choice"], r["lenient_choice"], r["effective_margin"]))
    d = pd.DataFrame(rows, columns=["condition", "pair_id", "language", "order", "first", "second", "strict",
                                    "lenient", "margin"])
    assert len(d) == 17 * 6000 and not d.duplicated(["condition", "pair_id", "order"]).any()
    return d


def load_g4_archive() -> pd.DataFrame:
    """archived Gemma4 reduced grid + extensions (same files as e7b_analyze.archive_gemma4); lenient-type parse only."""
    base = ROOT / "original_archive/results/rq2_reliability"
    files = [base / "reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl",
             base / "reduced_grid_extensions/blur12_extension/raw_calls/gemma4_blur12_raw.jsonl",
             base / "reduced_grid_extensions/friendly_extension/raw_calls/gemma4_friendly_raw.jsonl"]
    rows = []
    for f in files:
        for x in open(f):
            r = json.loads(x)
            rows.append((r["condition"], r["pair_id"], r["language"], r["order"], r["snippet_first"],
                         r["snippet_second"], r["parsed_choice"], r["parsed_choice"], r["margin"]))
    d = pd.DataFrame(rows, columns=["condition", "pair_id", "language", "order", "first", "second", "strict",
                                    "lenient", "margin"])
    assert len(d) == 60000 and not d.duplicated(["condition", "pair_id", "order"]).any()
    return d


def load_qwen_archive() -> pd.DataFrame:
    """archived Qwen2.5 full grid, pair level (same rows as e7b_analyze.archive_qwen)."""
    a = pd.read_csv(ROOT / "original_archive/results/rq2_reliability/full_grid_2models/A_B_PAIR_LEVEL.csv",
                    usecols=["experiment", "condition", "model", "language", "pair_id", "snippet_i", "snippet_j",
                             "selected_ab", "selected_ba", "margin_ab", "margin_ba"])
    a = a[(a.model == "Qwen/Qwen2.5-VL-7B-Instruct") & ~((a.experiment == "perturbation") & (a.condition == "baseline"))]
    assert len(a) == 17 * 3000 and not a.duplicated(["condition", "pair_id"]).any()
    return pd.DataFrame(dict(condition=a.condition, pair_id=a.pair_id, language=a.language, snippet_i=a.snippet_i,
                             snippet_j=a.snippet_j, sel_ab=a.selected_ab.where(a.selected_ab.notna(), None),
                             sel_ba=a.selected_ba.where(a.selected_ba.notna(), None), m_ab=a.margin_ab,
                             m_ba=a.margin_ba)).reset_index(drop=True)


def to_pairs(d: pd.DataFrame, parser: str) -> pd.DataFrame:
    """calls -> one row per condition x pair: snippet chosen per order (None = unparsed) and margins."""
    x = d.assign(sel=np.where(d[parser] == "A", d["first"], np.where(d[parser] == "B", d["second"], None)))
    ab, ba = x[x.order == "AB"], x[x.order == "BA"]
    m = ab.merge(ba, on=["condition", "pair_id", "language"], suffixes=("_ab", "_ba"), validate="one_to_one")
    assert (m.first_ab == m.second_ba).all() and (m.second_ab == m.first_ba).all()
    return pd.DataFrame(dict(condition=m.condition, pair_id=m.pair_id, language=m.language, snippet_i=m.first_ab,
                             snippet_j=m.second_ab, sel_ab=m.sel_ab, sel_ba=m.sel_ba, m_ab=m.margin_ab,
                             m_ba=m.margin_ba))


def outcome3(p: pd.DataFrame) -> np.ndarray:
    """per pair: 'i' / 'j' (accepted: same snippet in both orders) or 'D' (deferred: discordant or unparsed)."""
    a, b = p.sel_ab.to_numpy(dtype=object), p.sel_ba.to_numpy(dtype=object)
    ok = np.array([isinstance(s, str) for s in a]) & np.array([isinstance(s, str) for s in b])
    acc = ok & (a == b)
    return np.where(acc & (a == p.snippet_i.to_numpy()), "i", np.where(acc, "j", "D"))


def grid_tables(pairs: pd.DataFrame, keep: pd.Index) -> dict[str, pd.DataFrame]:
    """condition -> pair table indexed by pair_id (only the kept pairs, fixed order)."""
    pairs = pairs[pairs.pair_id.isin(keep)]
    out = {c: q.set_index("pair_id").loc[keep] for c, q in pairs.groupby("condition")}
    for c, q in out.items():
        assert len(q) == len(keep)
    return out


def kappa(x: np.ndarray, y: np.ndarray, cats) -> tuple[float, float, float]:
    """observed disagreement, chance-expected disagreement (independent marginals), Cohen's kappa."""
    n = len(x)
    po = float((x == y).mean()) if n else np.nan
    pe = float(sum((x == c).mean() * (y == c).mean() for c in cats)) if n else np.nan
    k = (po - pe) / (1 - pe) if n and pe < 1 else np.nan
    return 1 - po, 1 - pe, k


def lang_weights(snip_i: dict, snip_j: dict) -> dict:
    """E7 bootstrap: per language one weight matrix from default_rng(S.SEED) (as e7b_analyze / e7_flips)."""
    clus = S.snippet_clusters()
    return {l: S.pair_weights(clus[snip_i[l]].to_numpy(), clus[snip_j[l]].to_numpy(), np.random.default_rng(S.SEED))
            for l in LANGS}
