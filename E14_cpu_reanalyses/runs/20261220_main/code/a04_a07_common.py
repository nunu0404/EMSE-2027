"""Shared helpers for E14 analyses A04 and A07 (CPU only, no model call).

Everything here reads existing result folders read-only. Bootstrap helpers reproduce the draw order of each
source experiment exactly (E8: fresh default_rng(20261216) per language, pair weight = product of endpoint
counts, same-group pair uses the count once; E1: one default_rng(20261216) for the full scope, languages in
order java/python/cuda, chunks of 500, float32 counts, plain product; E2: one default_rng(20261216), one
pair_weights call per language in order java/python/cuda, same-group rule as E8).
"""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../.."))  # package root

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(_REPRO_ROOT + "")
RUN = ROOT / "E14_cpu_reanalyses/runs/20261220_main"
if __import__("os").environ.get("E14_SMOKE_B"):
    RUN = Path(__import__("os").environ["E14_SMOKE_OUT"])
LABEL_DIR = ROOT / "labels_dorn_corrected"
PKG = ROOT / "original_archive"
FB = PKG / "data/features_and_baseline_predictions"
E8 = ROOT / "E8_reanalysis_existing_data/runs/20261217_main"
E1 = ROOT / "E1_text_vs_image"
E2_RUNS = {"P0+": ROOT / "E2_E6/E2/runs/20261216_main", "P0": ROOT / "E2_E6/E2/runs/20261217_p0_unchanged"}
REFIT = ROOT / "results/dorn_java_realign/tables/baselines_java_pair_level_corrected.csv"

SEED, B = 20261216, 10_000
SMOKE = bool(__import__("os").environ.get("E14_SMOKE_B"))   # development smoke test only (never for reported output)
if SMOKE:
    B = int(__import__("os").environ["E14_SMOKE_B"])
LANGS = ["java", "python", "cuda"]
JUDGES = {"gemma4": "Gemma4-12B", "qwen": "Qwen2.5-VL-7B", "internvl3_5": "InternVL3.5-8B",
          "gemma": "Gemma-3-12B", "qwen3": "Qwen3-VL-8B"}
GRID = np.round(np.arange(0.05, 1.0001, 0.05), 2)

# five zero-training cue rules (pre-declared set); every rule prefers the snippet with the SMALLER value
CUES = ["mean_nonempty_line_length", "max_line_length", "characters", "line_count", "tokens"]
# layout-only forest: 7 line features + 3 indentation features of the archived source-feature table
LAYOUT_FEATURES = ["feature_loc_total", "feature_loc_nonempty", "feature_blank_line_ratio",
                   "feature_comment_line_ratio", "feature_avg_line_length",
                   "feature_avg_nonempty_line_length", "feature_max_line_length",
                   "feature_indent_mean", "feature_indent_max", "feature_indent_std"]
# token pattern of the archived feature extractor (original_archive/code/00_data_preparation/extract_features.py)
TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_$][A-Za-z0-9_$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||[-+*/%=&|!<>^~?:;.,()[\]{}]'
)


# ------------------------------------------------------------------ snippet cues
def display_text(code: str) -> str:
    """CRLF -> LF, tab -> 4 columns, trailing newlines removed."""
    return code.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ").rstrip("\n")


def cue_values(code: str) -> dict:
    t = display_text(code)
    lines = t.split("\n")
    nonempty = [len(l) for l in lines if l.strip()]
    return {"mean_nonempty_line_length": float(np.mean(nonempty)) if nonempty else 0.0,
            "max_line_length": float(max(len(l) for l in lines)),
            "characters": float(len(t)),
            "line_count": float(len(lines)),
            "tokens": float(len(TOKEN_RE.findall(code)))}


def snippet_table() -> pd.DataFrame:
    """rq0_id-indexed table of the five cue values (computed from raw_code, which is not kept)."""
    s = pd.read_csv(LABEL_DIR / "snippets_552_with_human_ratings.csv", usecols=["rq0_id", "language", "raw_code"])
    rows = [dict(rq0_id=r.rq0_id, language=r.language, **cue_values(r.raw_code)) for r in s.itertuples()]
    return pd.DataFrame(rows).set_index("rq0_id")


def cue_decision(vi: np.ndarray, vj: np.ndarray, pref_i: np.ndarray):
    """-> (pick_i: +1 / -1 / 0 tie, correct (ties = error), confidence = |log(vi/vj)|)."""
    pick = np.sign(vj - vi)                      # smaller value preferred
    correct = np.where(pick > 0, pref_i, np.where(pick < 0, ~pref_i, False))
    with np.errstate(divide="ignore", invalid="ignore"):
        conf = np.abs(np.log(vi / vj))
    conf = np.where(np.isfinite(conf), conf, np.where(vi == vj, 0.0, np.inf))
    return pick, correct, conf


def snippet_clusters() -> pd.Series:
    """rq0_id -> whitespace-normalised source group (identical definition in E1, E2, E8)."""
    snip = pd.read_csv(LABEL_DIR / "snippets_552_with_human_ratings.csv", usecols=["rq0_id", "language", "raw_code"])
    key = snip.language + "\x00" + snip.raw_code.map(lambda s: re.sub(r"\s+", " ", s).strip())
    return pd.Series(key.groupby(key).ngroup().to_numpy(), index=snip.rq0_id)


# ------------------------------------------------------------------ bootstrap
def pair_weights_e8(ci, cj, rng, reps=None):
    """E8 / E2 rule (copied from E2_E6/common/stats.py)."""
    reps = B if reps is None else reps
    clusters = np.unique(np.concatenate([ci, cj]))
    idx = {c: k for k, c in enumerate(clusters)}
    gi = np.array([idx[c] for c in ci]); gj = np.array([idx[c] for c in cj])
    G = len(clusters)
    counts = rng.multinomial(G, np.full(G, 1.0 / G), size=reps).astype(np.float64)
    w = counts[:, gi] * counts[:, gj]
    same = gi == gj
    if same.any():
        w[:, same] = counts[:, gi[same]]
    return w


def weights_e8(pairs: pd.DataFrame, clus: pd.Series) -> dict:
    """E8: fresh default_rng(SEED) per language; pairs in label-file order."""
    out = {}
    for lang in LANGS:
        d = pairs[pairs.language == lang]
        out[lang] = pair_weights_e8(clus[d.snippet_i].to_numpy(), clus[d.snippet_j].to_numpy(),
                                    np.random.default_rng(SEED))
    return out


def weights_e1(design: pd.DataFrame) -> dict:
    """E1 (full scope): one rng, languages in order, chunks of 500, float32 counts, plain product."""
    rng = np.random.default_rng(SEED)
    out = {}
    for lang in LANGS:
        dl = design[design.language == lang]
        clusters = np.unique(np.concatenate([dl.cluster_i, dl.cluster_j]))
        index = {c: k for k, c in enumerate(clusters)}
        gi = dl.cluster_i.map(index).to_numpy(); gj = dl.cluster_j.map(index).to_numpy()
        G = len(clusters)
        chunks = []
        for start in range(0, B, 500):
            n = min(500, B - start)
            counts = rng.multinomial(G, np.full(G, 1.0 / G), size=n).astype(np.float32)
            chunks.append(counts[:, gi] * counts[:, gj])
        out[lang] = np.concatenate(chunks).astype(np.float64)
    return out


def weights_e2(design: pd.DataFrame) -> dict:
    """E2: one rng, pair_weights per language in order (design = E2 pair order with cX, cY)."""
    rng = np.random.default_rng(SEED)
    return {l: pair_weights_e8(design.cX.to_numpy()[design.language.to_numpy() == l],
                               design.cY.to_numpy()[design.language.to_numpy() == l], rng) for l in LANGS}


def ci(x):
    x = np.asarray(x, float)
    if not np.isfinite(x).any():
        return (np.nan, np.nan)
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def boot_p(x) -> float:
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    le, ge = (x <= 0).sum(), (x >= 0).sum()
    return float(min(1.0, 2 * (min(le, ge) + 1) / (len(x) + 1)))


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[k]))
        out[k] = running
    return out


def wmean(values: np.ndarray, W: np.ndarray):
    """point and bootstrap replicates of a mean; NaN = not in the sample (denominator recomputed)."""
    ok = ~np.isnan(values)
    v = values[ok]
    pt = float(v.mean()) if len(v) else np.nan
    num = W[:, ok] @ v
    den = W[:, ok].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bt = np.where(den > 0, num / den, np.nan)
    return pt, bt


def incl(conf, k):
    """E8: inclusion weights of the k most confident items; ties at the cut share the remaining places."""
    n = len(conf)
    if k >= n:
        return np.ones(n)
    thr = np.sort(conf)[::-1][int(np.ceil(k)) - 1]
    w = (conf > thr).astype(float)
    tied = conf == thr
    w[tied] = (k - w.sum()) / tied.sum()
    return w


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, m=""):
        print(m, flush=True)
        self.lines.append(str(m))

    def write(self, path: Path, marker: str):
        path.write_text("\n".join(self.lines) + f"\n{marker}\n")
