#!/usr/bin/env python3
"""Split-half noise ceiling of rating-derived pair directions.

The two functions below are copied unchanged from the noise-ceiling script of the original analysis
(sha256 cd5fa37f... of the full script); its driver and report writer are not shipped. a08_noise_ceiling.py imports
run_split_half_analysis() and the input paths below from this file.

Input paths point into this package. The rater-level rating matrices are not shipped: they are read from the
published benchmark archives that benchmarks/fetch_benchmarks.sh downloads (byte-identical to the files the original
analysis read) and extracted once into benchmarks/extracted/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
N_SPLITS = 1000

ROOT = Path(__file__).resolve().parents[4]
PAIRS_FILE = ROOT / "original_archive/data/pairs/rq1_pairs_9000_seed42.csv"
SNIPPETS_JAVA_FILE = ROOT / "original_archive/data/features_and_baseline_predictions/java/pooled_313_processed.csv"
SNIPPETS_EXT_FILE = ROOT / "benchmarks/snippet_locator.csv"  # rq0_id, language, original_snippet_id

_DOWNLOADS = ROOT / "benchmarks/downloads"
_EXTRACTED = ROOT / "benchmarks/extracted"


def _rating_file(archive: str, member: str) -> Path:
    out = _EXTRACTED / archive.removesuffix(".zip") / member
    if not out.exists():
        zpath = _DOWNLOADS / archive
        if not zpath.exists():
            raise SystemExit(f"{zpath} is missing: run benchmarks/fetch_benchmarks.sh first")
        import zipfile
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zipfile.ZipFile(zpath).read(member))
    return out


DORN_PYTHON_FILE = _rating_file("DatasetDorn.zip", "dataset/scores/python.csv")
DORN_CUDA_FILE = _rating_file("DatasetDorn.zip", "dataset/scores/cuda.csv")
DORN_JAVA_FILE = _rating_file("DatasetDorn.zip", "dataset/scores/java.csv")
BUSE_JAVA_FILE = _rating_file("DatasetBW.zip", "oracle.csv")
SCALABRINO_JAVA_FILE = _rating_file("Dataset.zip", "Dataset/scores.csv")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_split_half_analysis(
    matrix: np.ndarray,  # shape (n_raters, n_snippets)
    idx_i: np.ndarray,   # indices of snippet_i for each pair
    idx_j: np.ndarray,   # indices of snippet_j for each pair
    difficulties: np.ndarray,  # array of difficulty strings ("easy", "medium", "hard")
    rng: np.random.Generator,
    n_splits: int = N_SPLITS,
) -> dict[str, Any]:
    n_raters, n_snippets = matrix.shape
    is_odd = (n_raters % 2 != 0)
    effective_raters = n_raters - 1 if is_odd else n_raters
    half_size = effective_raters // 2

    # Full rater mean and standardized difference
    all_means = np.nanmean(matrix, axis=0)
    all_z = (all_means - np.mean(all_means)) / np.std(all_means, ddof=0)
    all_dz = all_z[idx_i] - all_z[idx_j]
    all_dir = np.sign(all_dz)

    n_pairs = len(idx_i)
    unique_bins = ["easy", "medium", "hard"]

    # Storage for splits
    split_agrees = {b: np.zeros(n_splits, dtype=float) for b in unique_bins + ["pooled"]}
    half_all_agrees = {b: np.zeros(n_splits, dtype=float) for b in unique_bins + ["pooled"]}
    dz_diff_all = {b: [] for b in unique_bins + ["pooled"]}

    for s in range(n_splits):
        perm = rng.permutation(n_raters)
        # If odd, drop the last rater at random (perm[effective_raters] is left out)
        h1_idx = perm[:half_size]
        h2_idx = perm[half_size:effective_raters]

        h1 = matrix[h1_idx]
        h2 = matrix[h2_idx]

        m1 = np.nanmean(h1, axis=0)
        m2 = np.nanmean(h2, axis=0)

        z1 = (m1 - np.mean(m1)) / np.std(m1, ddof=0)
        z2 = (m2 - np.mean(m2)) / np.std(m2, ddof=0)

        dz1 = z1[idx_i] - z1[idx_j]
        dz2 = z2[idx_i] - z2[idx_j]

        dir1 = np.sign(dz1)
        dir2 = np.sign(dz2)

        # Agreement: 1.0 for match, 0.5 for tie, 0.0 for mismatch
        agree_split = np.where(dir1 == dir2, np.where(dir1 != 0, 1.0, 0.5), 0.0)
        agree_h1_all = np.where(dir1 == all_dir, np.where(dir1 != 0, 1.0, 0.5), 0.0)
        agree_h2_all = np.where(dir2 == all_dir, np.where(dir2 != 0, 1.0, 0.5), 0.0)
        agree_half_all = 0.5 * (agree_h1_all + agree_h2_all)

        abs_dz_diff = np.abs(dz1 - dz2)

        for b in unique_bins:
            mask = (difficulties == b)
            split_agrees[b][s] = np.mean(agree_split[mask])
            half_all_agrees[b][s] = np.mean(agree_half_all[mask])
            dz_diff_all[b].append(abs_dz_diff[mask])

        split_agrees["pooled"][s] = np.mean(agree_split)
        half_all_agrees["pooled"][s] = np.mean(agree_half_all)
        dz_diff_all["pooled"].append(abs_dz_diff)

    results = {}
    for b in unique_bins + ["pooled"]:
        mask = (difficulties == b) if b != "pooled" else np.ones(n_pairs, dtype=bool)
        n_pairs_bin = int(mask.sum())
        all_dz_bin = all_dz[mask]

        # Concatenate absolute half-to-half differences
        all_diffs_b = np.concatenate(dz_diff_all[b])
        med_dz_diff = float(np.median(all_diffs_b))
        prop_in_noise = float(np.mean(np.abs(all_dz_bin) < med_dz_diff))

        results[b] = {
            "n_pairs": n_pairs_bin,
            "n_raters": n_raters,
            "effective_raters": effective_raters,
            "half_size": half_size,
            "split_half_mean": float(np.mean(split_agrees[b])),
            "split_half_ci_low": float(np.percentile(split_agrees[b], 2.5)),
            "split_half_ci_high": float(np.percentile(split_agrees[b], 97.5)),
            "half_vs_all_mean": float(np.mean(half_all_agrees[b])),
            "half_vs_all_ci_low": float(np.percentile(half_all_agrees[b], 2.5)),
            "half_vs_all_ci_high": float(np.percentile(half_all_agrees[b], 97.5)),
            "median_abs_half_to_half_dz_diff": med_dz_diff,
            "prop_pairs_in_noise_band": prop_in_noise,
        }
    return results
