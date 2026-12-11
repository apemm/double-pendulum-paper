"""Single precision against 24-bit MPFR, value by value.

classroom.py integrates in NumPy's float32. runs.py integrates the same
operations in the same order with a 24-bit MPFR significand. This script
compares the 2 at every saved time (every 1/16 time unit up to t = 160) for
each step 2**-k, k = 4..17, once with NumPy's float32 sine and cosine and once
with the sine and cosine computed in double precision and then rounded.

Needs the saved 24-bit runs in data/raw (made by runs.py).

Usage:  python single_check.py
Writes data/single_check.json. About 15 minutes.
"""

from __future__ import annotations

import json
import math
import pickle
import time
from pathlib import Path

import numpy as np

import classroom

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
T_END = 160
KS = range(4, 18)


def mpfr_run(k):
    with open(RAW / f"h_p024_k{k:02d}_T{T_END}.pkl", "rb") as fh:
        traj = pickle.load(fh)["traj"]
    # A 24-bit value converts to a double without rounding.
    return np.array([[float(v) for v in row] for row in traj])


def compare(a, b):
    """Number of saved states that differ, and the first time they do."""
    a = np.asarray(a, dtype=float)
    differ = (a != b).any(axis=1)
    first = int(np.flatnonzero(differ)[0]) if differ.any() else None
    return {
        "equal": not bool(differ.any()),
        "states": int(len(b)),
        "states_differing": int(differ.sum()),
        "first_difference_t": None if first is None else first / 16,
    }


def main():
    y0 = (math.pi / 2, math.pi / 2, 0.0, 0.0)
    out = {"t_end": T_END, "numpy": np.__version__, "rounded": {}, "numpy_sincos": {}}
    t0 = time.time()
    for k in KS:
        ref = mpfr_run(k)
        out["rounded"][str(k)] = compare(classroom.run(k, T_END, y0, single="rounded"), ref)
        out["numpy_sincos"][str(k)] = compare(classroom.run(k, T_END, y0, single=True), ref)
        print(k, out["rounded"][str(k)], out["numpy_sincos"][str(k)], flush=True)
    out["rounded_equal_k"] = [k for k in KS if out["rounded"][str(k)]["equal"]]
    out["numpy_equal_k"] = [k for k in KS if out["numpy_sincos"][str(k)]["equal"]]
    out["seconds"] = round(time.time() - t0)
    with open(ROOT / "data" / "single_check.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("equal with correctly rounded functions at k =", out["rounded_equal_k"])


if __name__ == "__main__":
    main()
