"""Shared statistics helpers (cluster bootstrap, percentile CI, bootstrap p, Holm)."""
from __future__ import annotations
_REPRO_ROOT = __import__("os").environ.get("REPRO_ROOT") or __import__("os").path.normpath(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "../../../../.."))  # package root
import os
import re
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 20261216
B = 10_000
PKG = Path(_REPRO_ROOT + "/original_archive")
LABEL_DIR = Path(os.environ["LABEL_DIR"])   # dornfix: label files come from LABEL_DIR (set by the job, no default)


def snippet_clusters() -> pd.Series:
    """rq0_id -> id of its whitespace-normalised source group (within language)."""
    groups = PKG / "data/snippets/snippet_source_groups.csv"
    if groups.exists():  # replication package: ids computed by this function on the benchmark code (not shipped)
        g = pd.read_csv(groups)
        return pd.Series(g.source_group.to_numpy(), index=g.rq0_id)
    snip = pd.read_csv(LABEL_DIR / "snippets_552_with_human_ratings.csv",
                       usecols=["rq0_id", "language", "raw_code"])
    key = snip.language + "\x00" + snip.raw_code.map(lambda s: re.sub(r"\s+", " ", s).strip())
    return pd.Series(key.groupby(key).ngroup().to_numpy(), index=snip.rq0_id)


def pair_weights(ci: np.ndarray, cj: np.ndarray, rng: np.random.Generator, reps: int = B):
    """(reps, n_pairs) weights: product of the two end points' draw counts; a pair whose
    end points are in the same group uses that group's count once."""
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


def cluster_weights(c: np.ndarray, rng: np.random.Generator, reps: int = B):
    """(reps, n_units) weights for units that each belong to one cluster."""
    clusters = np.unique(c)
    idx = {v: k for k, v in enumerate(clusters)}
    g = np.array([idx[v] for v in c])
    G = len(clusters)
    counts = rng.multinomial(G, np.full(G, 1.0 / G), size=reps).astype(np.float64)
    return counts[:, g]


def wmean(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted mean of `values` (n,) with NaN = not in the sample, for weights (reps, n).
    The denominator is recomputed in every replicate; empty -> NaN."""
    ok = ~np.isnan(values)
    num = w[:, ok] @ values[ok]
    den = w[:, ok].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ci(x: np.ndarray):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def boot_p(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    le, ge = (x <= 0).sum(), (x >= 0).sum()
    return float(min(1.0, 2 * (min(le, ge) + 1) / (len(x) + 1)))


def holm(pvals: dict) -> dict:
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvals[k]))
        out[k] = running
    return out
