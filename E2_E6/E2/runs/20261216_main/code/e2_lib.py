"""E2 estimands (pure functions, used by the analysis and by the mock-judge tests).

x has shape (n_pairs, 4) with columns CELLS; entries 1.0 = X chosen, 0.0 = Y chosen,
NaN = invalid / missing.  Cell (o, l): o = XY (X shown first) or YX (X shown second),
l = label printed before X.
"""
import numpy as np

CELLS = [("XY", "A"), ("XY", "B"), ("YX", "A"), ("YX", "B")]
# position effect: X first minus X second, averaged over X's label
POS = np.array([+0.5, +0.5, -0.5, -0.5])
# label effect: X labelled A minus X labelled B, averaged over X's position
LAB = np.array([+0.5, -0.5, +0.5, -0.5])


def pair_contrast(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Within-pair contrast on complete cases (NaN where any of the four cells is missing)."""
    return x @ coef  # NaN propagates


def bounds(x: np.ndarray, coef: np.ndarray):
    """Per-pair worst/best values with every missing x set to 0 or 1."""
    lo_fill = np.where(coef > 0, 0.0, 1.0)
    hi_fill = np.where(coef > 0, 1.0, 0.0)
    lo = np.where(np.isnan(x), lo_fill, x) @ coef
    hi = np.where(np.isnan(x), hi_fill, x) @ coef
    return lo, hi


def x_from_choice(choice, first_label, x_is_first):
    """Map a returned letter to 'X chosen' through the printed labels (never by position)."""
    if choice not in ("A", "B"):
        return np.nan
    chose_first = choice == first_label
    return 1.0 if chose_first == x_is_first else 0.0
