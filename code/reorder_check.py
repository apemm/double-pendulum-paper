"""How much the roundoff-limited horizons depend on the order of operations.

The same RK4 step and the same equations of motion as dp.py, with the
arithmetic grouped differently. In exact arithmetic the two programs compute
the same numbers. In p-bit arithmetic they round differently, so their
horizons differ wherever roundoff matters and agree wherever truncation
dominates.

Needs the 237-bit reference in data/raw (code/runs.py). Writes
data/reorder.json.

Usage:  python reorder_check.py [n_workers]
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import gmpy2
import numpy as np
from gmpy2 import mpfr, sin, cos

ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = (24, 32, 40, 53, 64)
KS = list(range(4, 17))
T_END = 160
SAVE_K = 4


def rhs(t1, t2, w1, w2):
    """Equations (1) and (2), factored and with separate sin and cos calls."""
    d = t2 - t1
    s, c = sin(d), cos(d)
    den = 2 - c * c
    a1 = (s * (c * w1 * w1 + w2 * w2) + c * sin(t2) - 2 * sin(t1)) / den
    a2 = (2 * c * sin(t1) - s * (2 * w1 * w1 + c * w2 * w2) - 2 * sin(t2)) / den
    return a1, a2


def integrate(prec, k, t_end=T_END):
    ctx = gmpy2.get_context()
    ctx.precision = prec
    ctx.round = gmpy2.RoundToNearest
    h = mpfr(1) / (1 << k)
    half_pi = gmpy2.const_pi() / 2
    y = [half_pi, +half_pi, mpfr(0), mpfr(0)]

    def f(y):
        a1, a2 = rhs(*y)
        return [y[2], y[3], a1, a2]

    per_save = 1 << (k - SAVE_K)
    out = [tuple(y)]
    for _ in range(t_end << SAVE_K):
        for _ in range(per_save):
            k1 = f(y)
            k2 = f([u + h * v / 2 for u, v in zip(y, k1)])
            k3 = f([u + h * v / 2 for u, v in zip(y, k2)])
            k4 = f([u + h * v for u, v in zip(y, k3)])
            y = [u + h * (a + 2 * b + 2 * c + d) / 6
                 for u, a, b, c, d in zip(y, k1, k2, k3, k4)]
        out.append(tuple(y))
    return out


def job(a):
    import analysis
    import runs
    p, k = a
    traj = integrate(p, k)
    ref = analysis.load("h", runs.P_REF, runs.K_REF, runs.T_MAIN)
    t = np.arange(len(ref)) * 2.0 ** -SAVE_K
    ld = analysis.log10_bob_distance(traj, ref)
    return p, k, analysis.horizon(t, ld, analysis.MAIN_THRESHOLD)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    grid = sorted(((p, k) for p in PRECISIONS for k in KS), key=lambda a: -a[1])
    with Pool(n) as pool:
        res = sorted(pool.map(job, grid, chunksize=1))
    S = json.loads((ROOT / "data" / "summary.json").read_text())
    out = {}
    for p in PRECISIONS:
        ours = dict(zip(S["mixed"][str(p)]["k"], S["mixed"][str(p)]["horizon"]))
        alt = {k: T for q, k, T in res if q == p}
        diff = [alt[k] - ours[k] for k in KS]
        kb = max(alt, key=lambda k: alt[k])
        out[str(p)] = {"k": KS, "horizon": [alt[k] for k in KS],
                       "horizon_dp": [ours[k] for k in KS],
                       "best_k": kb, "best_T": alt[kb],
                       "max_abs_diff": float(np.nanmax(np.abs(diff)))}
        print(p, "best", kb, alt[kb], "max |diff|", out[str(p)]["max_abs_diff"])
        print("   ", [f"{d:+.1f}" for d in diff])
    (ROOT / "data" / "reorder.json").write_text(json.dumps(out, indent=1))
