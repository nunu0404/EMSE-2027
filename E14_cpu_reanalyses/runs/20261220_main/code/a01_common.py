#!/usr/bin/env python3
"""Shared loaders for E14 A01 and A03 (five-judge E7 grid, 20261217_other_models).

The loaders and parsers are imported, unchanged, from the source experiment's corrected-label analysis code
(E7 20261217_other_models/code/dornfix/e7b_analyze.py and e7_flips.py). LABEL_DIR is set to labels_dorn_corrected/
before the import, exactly as code/dornfix/analyze_job_dornfix.sh does for analysis_dornfix/.

Only addition: `archive_reduced()` generalises e7b_analyze.archive_gemma4() to the other two archived reduced-grid
judges (Gemma-3-12B, InternVL3.5-8B); the diff against archive_gemma4() is in a01_common_diff.txt.
Nothing is written by this module (sys.dont_write_bytecode is set by the imported modules)."""
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(_REPRO_ROOT + "")
LABEL_DIR = ROOT / "labels_dorn_corrected"
os.environ.setdefault("LABEL_DIR", str(LABEL_DIR))
assert Path(os.environ["LABEL_DIR"]) == LABEL_DIR, "A01/A03 use the corrected labels only"
E7 = ROOT / "E7_rq2_fullgrid_gemma4/runs/20261217_other_models"
sys.path.insert(0, str(E7 / "code/dornfix"))
sys.path.insert(0, str(ROOT / "E2_E6/common"))
import e7b_analyze as E  # noqa: E402  (source loaders/parsers, corrected-label copy)
import e7_flips as F  # noqa: E402  (contrast groups, rubric classes)
import stats as S  # noqa: E402  (bootstrap helpers, SEED, B)

RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
MODELS = ["qwen", "gemma4", "internvl3_5", "gemma", "qwen3"]
NAMES = E.NAMES
BASE = E.BASE
LANGS = E.LANGS
CONDS = F.GRID + F.PERT
ANCHORED = [c for c in CONDS if c != BASE]          # the 16 contrasts against the baseline rendering
assert len(ANCHORED) == 16 and BASE in F.GRID
# one-factor contrasts inside the 12-cell grid (all cells): theme 12, font size 6, wrap width 6 (e7_flips.GROUPS)
GRID_ONE_FACTOR = [(g, a, b) for g in ("theme", "font_size", "wrap_width") for a, b in F.GROUPS[g]]
assert len(GRID_ONE_FACTOR) == 24
OUTCOMES = ["correct", "incorrect", "deferred"]


def short(c: str) -> str:
    """readable condition label"""
    if "__fs" in c:
        t, fs, w, _ = c.split("__")
        return f"{t}/{fs[2:]}px/{w[4:]}col"
    return c


def anchored_kind(c: str) -> str:
    """what the anchored contrast BASE -> c changes (single-factor kinds as in e7_flips.RUBRIC; else 'mixed')"""
    single = {F.cond("friendly_light", 20, 80): "theme", F.cond("mono_light", 20, 80): "theme",
              F.cond("monokai_dark", 24, 80): "font_size", F.cond("monokai_dark", 20, 60): "wrap_width"}
    if c in single:
        return single[c]
    if c in F.PERT:
        return c
    return "mixed (" + "+".join(k for k, (x, y) in (("theme", ("monokai_dark", c.split("__")[0])),
                                                   ("font_size", ("fs20", c.split("__")[1])),
                                                   ("wrap_width", ("wrap80", c.split("__")[2]))) if x != y) + ")"


def rubric(kind: str) -> str:
    return F.RUBRIC.get(kind, "mixed")


def load_model(key: str, log, check: bool = True) -> pd.DataFrame:
    """all 17 x 6,000 calls of one model, via the source loader (with its frozen-file checks)."""
    return E.load_calls(E.raw_dir(key), key, log, check=check)


def pairs(calls: pd.DataFrame, parser: str, g: pd.Series) -> pd.DataFrame:
    """source pair measures (2,938 analysed pairs x 17 conditions) plus the order-averaged margin c (same formula as
    e7b_analyze.pair_measures) and the three-way outcome used for the transitions."""
    P = E.pair_measures(E.to_pairs(calls, parser), g).reset_index(drop=True)
    assert len(P) == 17 * len(g)
    c = ((P.m_ab - P.m_ba) / 2).fillna(0.0).to_numpy()
    out = np.where(P.correct, "correct", np.where(P.accepted, "incorrect", "deferred"))
    return P.assign(c=c, outcome=out)


def by_condition(P: pd.DataFrame) -> dict:
    """condition -> pair table indexed by pair_id, all in the baseline's sorted pair order"""
    ids = sorted(P.pair_id.unique())
    return {c: q.set_index("pair_id").loc[ids] for c, q in P.groupby("condition")}


# ---- archived four-judge series (read-only package) -------------------------------------------------------------
RQ2 = E.RQ2
ARCHIVE_FILES = {
    "gemma4": [RQ2 / "reduced_grid_3models/gemma4/raw_calls/gemma4_12b_reduced_raw.jsonl",
                         RQ2 / "reduced_grid_extensions/blur12_extension/raw_calls/gemma4_blur12_raw.jsonl",
                         RQ2 / "reduced_grid_extensions/friendly_extension/raw_calls/gemma4_friendly_raw.jsonl"],
    "gemma": [RQ2 / "reduced_grid_3models/gemma/raw_calls/gemma_3_12b_reduced_raw.jsonl",
              RQ2 / "reduced_grid_extensions/blur12_extension/raw_calls/gemma3_blur12_raw.jsonl",
              RQ2 / "reduced_grid_extensions/friendly_extension/raw_calls/gemma3_friendly_raw.jsonl"],
    "internvl3_5": [RQ2 / "reduced_grid_3models/internvl3_5/raw_calls/internvl3_5_8b_reduced_raw.jsonl",
                    RQ2 / "reduced_grid_extensions/blur12_extension/raw_calls/internvl35_blur12_raw.jsonl",
                    RQ2 / "reduced_grid_extensions/friendly_extension/raw_calls/internvl35_friendly_raw.jsonl"],
}


def archive_reduced(key: str, g) -> pd.DataFrame:
    """copy of e7b_analyze.archive_gemma4() with the file list chosen by model key (diff: a01_common_diff.txt)."""
    files = ARCHIVE_FILES[key]
    rows = []
    for f in files:
        for x in open(f):
            r = json.loads(x)
            rows.append(dict(condition=r["condition"], pair_id=r["pair_id"], language=r["language"], order=r["order"],
                             first=r["snippet_first"], second=r["snippet_second"], strict=None, lenient=r["parsed_choice"],
                             margin=r["margin"], raw_output=r["raw_output"], argmax_ok=None))
    d = pd.DataFrame(rows)
    assert len(d) == 60000 and not d.duplicated(["condition", "pair_id", "order"]).any()
    return E.pair_measures(E.to_pairs(d, "lenient"), g)


def archive(key: str, g) -> pd.DataFrame:
    """archived pair measures (lenient-type archived parser) with c and outcome, for the four archived judges"""
    P = E.archive_qwen(g) if key == "qwen" else archive_reduced(key, g)
    P = P.reset_index(drop=True)
    c = ((P.m_ab - P.m_ba) / 2).fillna(0.0).to_numpy()
    return P.assign(c=c, outcome=np.where(P.correct, "correct", np.where(P.accepted, "incorrect", "deferred")))


def lang_weights(base: pd.DataFrame, clus) -> dict:
    """language -> (row positions in `base`, bootstrap weight matrix) exactly as e7b_analyze.metrics() builds them
    (pairs sorted by pair_id within language, seed S.SEED per language, B = S.B)."""
    out = {}
    for lang in LANGS:
        L = base[base.language == lang]
        ids = sorted(L.index)
        assert list(L.index) == ids
        pos = np.array([base.index.get_loc(i) for i in ids])
        W = S.pair_weights(clus[L.snippet_i].to_numpy(), clus[L.snippet_j].to_numpy(), np.random.default_rng(S.SEED))
        out[lang] = (pos, W)
    return out


def boot_ratio(lw: dict, num: np.ndarray, den: np.ndarray, langs=LANGS) -> np.ndarray:
    """bootstrap replicates of the pooled ratio sum(num)/sum(den) over `langs`, language-stratified cluster weights"""
    n = sum(lw[l][1] @ num[lw[l][0]] for l in langs)
    d = sum(lw[l][1] @ den[lw[l][0]] for l in langs)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / d
