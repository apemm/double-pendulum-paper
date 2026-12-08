"""Convergence of the two-trajectory exponent in step, separation and duration.

The estimate in lyapunov.py uses RK4 with h = 2**-7, shadow distance 1e-8 and
2e4 time units. Here the release of the paper is rerun with h = 2**-7 and
2**-8, shadow distances 1e-6, 1e-8 and 1e-10, and 4e4 time units, and the
running estimate is recorded at 1e4, 2e4 and 4e4. The computed orbits of the
variants separate after about 100 time units, so each variant samples a
different orbit on the same energy surface.

Usage:  python lyapunov_convergence.py     (writes data/lyapunov_convergence.json)
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from lyapunov import f, rk4

OUT = Path(__file__).resolve().parents[1] / "data" / "lyapunov_convergence.json"
D0S = (1e-6, 1e-8, 1e-10)
T_TOTAL = 40_000
MARKS = (10_000, 20_000, 40_000)
SEED = 165


def run(k):
    h = 2.0 ** -k
    n = len(D0S)
    d0 = np.array(D0S)
    y = np.array([np.full(n, np.pi / 2), np.full(n, np.pi / 2), np.zeros(n), np.zeros(n)])
    u = np.random.default_rng(SEED).normal(size=4)
    u /= np.linalg.norm(u)
    ys = y + d0 * u[:, None]
    total = np.zeros(n)
    marks = {}
    for i in range(T_TOTAL):
        for _ in range(1 << k):
            y = rk4(y, h)
            ys = rk4(ys, h)
        delta = ys - y
        d = np.linalg.norm(delta, axis=0)
        total += np.log(d / d0)
        ys = y + delta * (d0 / d)
        if i + 1 in MARKS:
            marks[str(i + 1)] = (total / (i + 1)).tolist()
    return k, marks


if __name__ == "__main__":
    with Pool(2) as pool:
        res = dict(pool.map(run, (7, 8)))
    out = {"d0": list(D0S), "h_exponent": [7, 8],
           "lambda": {str(k): res[k] for k in (7, 8)}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
