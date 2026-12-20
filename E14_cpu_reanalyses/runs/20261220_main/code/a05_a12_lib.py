"""Shared helpers for E14 analyses A05, A10, A11, A12 (read-only access to existing outputs).

Grid = E7 five-judge grid (20261217_other_models; Qwen3 from 20261219_qwen3_24gb). Pair set and human reference:
labels_dorn_corrected/rq2_pairs_3000_seed42.csv (2,938 pairs). Bootstrap of the grid analyses: E2_E6/common/stats.py
(snippet-cluster pair weights, one weight matrix per language built from the baseline pair order sorted by pair id,
seed 20261216, 10,000 replicates), exactly as e7b_analyze.py (dornfix copy)."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import os
import sys
from pathlib import Path

import numpy as np
import orjson
import pandas as pd

sys.dont_write_bytecode = True
EXP = Path(_REPRO_ROOT + "")
RUN = EXP / "E14_cpu_reanalyses/runs/20261220_main"
ANA = RUN / "analysis"
sys.path.insert(0, str(EXP / "E2_E6/common"))
import stats as S  # noqa: E402

GRID_RUNS = EXP / "E7_rq2_fullgrid_gemma4/runs"
GRID = GRID_RUNS / "20261217_other_models"
RAW = {"qwen": GRID / "raw_qwen", "gemma4": GRID / "raw_gemma4", "internvl3_5": GRID / "raw_internvl3_5",
       "gemma": GRID / "raw_gemma", "qwen3": GRID_RUNS / "20261219_qwen3_24gb/raw"}
RAW_GEMMA4_24GB = GRID_RUNS / "20261217_main/raw"
MODELS = ["qwen", "gemma4", "gemma", "qwen3", "internvl3_5"]
NAMES = {"qwen": "Qwen2.5-VL-7B", "gemma4": "Gemma4-12B", "internvl3_5": "InternVL3.5-8B",
         "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
LABELS = EXP / "labels_dorn_corrected"
BASE = "monokai_dark__fs20__wrap80__lnon"
LANGS = ["java", "python", "cuda"]
THEMES, FONTS, WRAPS = ("monokai_dark", "friendly_light", "mono_light"), (20, 24), (80, 60)
cond = lambda t, f, w: f"{t}__fs{f}__wrap{w}__lnon"  # noqa: E731
GRID_CONDS = [cond(t, f, w) for t in THEMES for f in FONTS for w in WRAPS]
PERT = ["no_indent", "no_blank_lines", "gaussian_sigma_1", "gaussian_sigma_2", "gaussian_sigma_4"]
ALL_CONDS = GRID_CONDS + PERT
CONTRASTS = [c for c in ALL_CONDS if c != BASE]          # 16 baseline-anchored contrasts
WRAP_PAIRS = [(cond(t, f, 80), cond(t, f, 60)) for t in THEMES for f in FONTS]
WRAP60_ANCHORED = (BASE, cond("monokai_dark", 20, 60))
assert len(CONTRASTS) == 16 and len(WRAP_PAIRS) == 6


def env_ok():
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1", "run with PYTHONDONTWRITEBYTECODE=1"


def gold_pairs() -> pd.DataFrame:
    p = pd.read_csv(LABELS / "rq2_pairs_3000_seed42.csv",
                    usecols=["protocol_pair_id", "snippet_i", "snippet_j", "language", "human_preference"])
    assert p.protocol_pair_id.is_unique and len(p) == 2938
    return p.rename(columns={"protocol_pair_id": "pair_id"}).set_index("pair_id")


def load_calls(raw_dir: Path, key: str, conds=None) -> pd.DataFrame:
    """one row per call (condition, pair_id, order) with both parsers' choices, margin and raw-output text."""
    rows = []
    files = sorted(raw_dir.glob(f"{key}__c*__*.jsonl"))
    files = [f for f in files if not f.name.endswith(".errors.jsonl")]
    assert len(files) == 17, (raw_dir, len(files))
    for f in files:
        c = f.name[len(key) + 2:].split("__", 1)[1][: -len(".jsonl")]
        if conds is not None and c not in conds:
            continue
        with open(f, "rb") as h:
            for line in h:
                r = orjson.loads(line)
                rows.append((r["condition"], r["pair_id"], r["language"], r["order"], r["snippet_first"],
                             r["snippet_second"], r["strict_choice"], r["lenient_choice"], r["effective_margin"],
                             r["raw_output"]))
    d = pd.DataFrame(rows, columns=["condition", "pair_id", "language", "order", "first", "second", "strict",
                                    "lenient", "margin", "raw_output"])
    assert not d.duplicated(["condition", "pair_id", "order"]).any()
    return d


def to_pairs(d: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """calls -> one row per condition x pair (pairs of the label file only); chosen snippet per order and parser,
    averaged margin c = (m_AB - m_BA)/2 (> 0 favours snippet_i; NaN margins -> 0, as in e7b_analyze.py)."""
    x = d[d.pair_id.isin(g.index)].copy()
    for p in ("strict", "lenient"):
        x["sel_" + p] = np.where(x[p] == "A", x["first"], np.where(x[p] == "B", x["second"], None))
    ab, ba = x[x.order == "AB"], x[x.order == "BA"]
    m = ab.merge(ba, on=["condition", "pair_id", "language"], suffixes=("_ab", "_ba"), validate="one_to_one")
    assert (m.first_ab == m.second_ba).all() and (m.second_ab == m.first_ba).all()
    out = pd.DataFrame(dict(condition=m.condition, pair_id=m.pair_id, language=m.language, snippet_i=m.first_ab,
                            snippet_j=m.second_ab, strict_ab=m.sel_strict_ab, strict_ba=m.sel_strict_ba,
                            lenient_ab=m.sel_lenient_ab, lenient_ba=m.sel_lenient_ba, m_ab=m.margin_ab,
                            m_ba=m.margin_ba, raw_ab=m.raw_output_ab, raw_ba=m.raw_output_ba))
    out["c"] = ((out.m_ab - out.m_ba) / 2).fillna(0.0)
    gi = g.loc[out.pair_id]
    assert (gi.snippet_i.to_numpy() == out.snippet_i.to_numpy()).all()
    out["gold"] = gi.human_preference.to_numpy()
    return out.sort_values(["condition", "pair_id"]).reset_index(drop=True)


def states(P: pd.DataFrame, parser: str) -> pd.DataFrame:
    """add accepted / chosen / state (correct, wrong, deferred) for one parser; d = order-averaged credit (ties 0.5)."""
    a, b = P[parser + "_ab"], P[parser + "_ba"]
    both = a.notna() & b.notna()
    acc = (both & (a == b)).to_numpy()
    chosen = np.where(acc, a.to_numpy(dtype=object), None)
    cor = acc & (chosen == P.gold.to_numpy())
    gs = np.where(P.gold.to_numpy() == P.snippet_i.to_numpy(), 1.0, -1.0)
    c = P.c.to_numpy()
    d = np.where(c == 0, 0.5, (np.sign(c) == gs).astype(float))
    st = np.where(acc, np.where(cor, "correct", "wrong"), "deferred")
    return P.assign(accepted=acc, chosen=chosen, correct=cor, state=st, d=d, d_tie=(c == 0))


def load_grid(key: str, conds=None, raw_dir: Path | None = None) -> pd.DataFrame:
    g = gold_pairs()
    return to_pairs(load_calls(raw_dir or RAW[key], key, conds), g)


def by_cond(P: pd.DataFrame) -> dict:
    """condition -> frame indexed by pair_id in sorted order."""
    return {c: q.set_index("pair_id").sort_index() for c, q in P.groupby("condition")}


def grid_weights(base: pd.DataFrame, reps: int = S.B) -> dict:
    """language -> (pair ids sorted, (reps, n) weights) exactly as e7b_analyze.metrics()."""
    clus = S.snippet_clusters()
    W = {}
    for lang in LANGS:
        f = base[base.language == lang].sort_index()
        W[lang] = (f.index.to_numpy(), S.pair_weights(clus[f.snippet_i].to_numpy(), clus[f.snippet_j].to_numpy(),
                                                       np.random.default_rng(S.SEED), reps))
    return W


def ratio_boot(num: np.ndarray, den: np.ndarray, w: np.ndarray):
    """point ratio and bootstrap replicates of sum(num)/sum(den) under weights w (reps, n)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        pt = num.sum() / den.sum() if den.sum() else np.nan
        bt = (w @ num) / (w @ den)
    return pt, bt


def fmt_ci(pt, lo, hi, scale=100, nd=1):
    return f"{scale * pt:.{nd}f} [{scale * lo:.{nd}f}, {scale * hi:.{nd}f}]"


class Log:
    def __init__(self, path: Path):
        self.path, self.lines = path, []

    def __call__(self, *m):
        s = " ".join(str(x) for x in m)
        print(s, flush=True)
        self.lines.append(s)

    def write(self, marker: str):
        self.lines.append(marker)
        self.path.write_text("\n".join(self.lines) + "\n")
        print(marker, flush=True)
