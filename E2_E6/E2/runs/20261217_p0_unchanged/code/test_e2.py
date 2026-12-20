#!/usr/bin/env python3
"""Mock-judge unit tests for the E2 estimands and the label -> snippet mapping.
Mock values never enter any result file."""
import csv, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2_lib as E

jobs = [j for j in csv.DictReader(open(HERE.parents[2] / "jobs.csv")) if j["route"] == "image"]
X = {j["pair"]: j["first"] for j in jobs if j["order"] == "AB"}
pairs = sorted(X)


def run(judge):
    x = np.full((len(pairs), 4), np.nan)
    for j in jobs:
        x_first = j["first"] == X[j["pair"]]
        x_label = j["first_label"] if x_first else j["second_label"]
        cell = E.CELLS.index(("XY" if x_first else "YX", x_label))
        x[pairs.index(j["pair"]), cell] = E.x_from_choice(judge(j, x_first), j["first_label"], x_first)
    assert not np.isnan(x).any()
    return 100 * E.pair_contrast(x, E.POS).mean(), 100 * E.pair_contrast(x, E.LAB).mean()


always_first = lambda j, xf: j["first_label"]
always_second = lambda j, xf: j["second_label"]
always_B = lambda j, xf: "B"
always_A = lambda j, xf: "A"
always_X = lambda j, xf: j["first_label"] if xf else j["second_label"]
always_Y = lambda j, xf: j["second_label"] if xf else j["first_label"]
expect = {"always_first": (always_first, (100, 0)), "always_second": (always_second, (-100, 0)),
          "always_B": (always_B, (0, -100)), "always_A": (always_A, (0, 100)),
          "always_X": (always_X, (0, 0)), "always_Y": (always_Y, (0, 0))}
for name, (judge, want) in expect.items():
    got = run(judge)
    assert np.allclose(got, want), (name, got, want)
    print(f"ok {name:14s} position={got[0]:+.1f} pp label={got[1]:+.1f} pp")
# bounds: one missing cell moves the contrast by at most 0.5 in each direction
x = np.array([[1.0, np.nan, 0.0, 0.0]])
lo, hi = E.bounds(x, E.POS)
assert (lo[0], hi[0]) == (0.5, 1.0), (lo, hi)
lo, hi = E.bounds(x, E.LAB)
assert (lo[0], hi[0]) == (0.0, 0.5), (lo, hi)
assert E.x_from_choice(None, "A", True) != E.x_from_choice(None, "A", True)  # NaN
print("ok bounds / invalid handling")
print("ALL_TESTS_PASSED")
