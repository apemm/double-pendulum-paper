"""An independent reference integrator: extrapolated modified midpoint rule.

Each macro step of length H = 2**-macro_k is taken by Gragg's modified midpoint
rule with n = 2, 4, ..., 2m substeps, and the m results are extrapolated to
zero substep as polynomials in the square of the substep (Aitken-Neville), which
gives a method of order 2m. Nothing is adaptive. The accuracy is checked by
repeating a run with a different macro step and comparing.

This shares only the right-hand side with the RK4 program in dp.py, so it tests
the RK4 reference at h = 2**-18 with a different method.
"""

from __future__ import annotations

import gmpy2
from gmpy2 import mpfr

from dp import rhs, SAVE_K


def _midpoint(y, H, n, two):
    h = H / n
    hh = 2 * h
    a1, a2 = rhs(y[0], y[1], y[2], y[3], two)
    z0 = y
    z1 = (y[0] + h * y[2], y[1] + h * y[3], y[2] + h * a1, y[3] + h * a2)
    for _ in range(n - 1):
        a1, a2 = rhs(z1[0], z1[1], z1[2], z1[3], two)
        z0, z1 = z1, (z0[0] + hh * z1[2], z0[1] + hh * z1[3], z0[2] + hh * a1, z0[3] + hh * a2)
    a1, a2 = rhs(z1[0], z1[1], z1[2], z1[3], two)
    f = (z1[2], z1[3], a1, a2)
    return [(z1[i] + z0[i] + h * f[i]) / 2 for i in range(4)]


def macro_step(y, H, m, two):
    ns = [2 * (j + 1) for j in range(m)]
    row = []
    for j in range(m):
        new = [_midpoint(y, H, ns[j], two)]
        for q in range(1, j + 1):
            r = mpfr(ns[j]) / ns[j - q]
            f = r * r - 1
            new.append([new[q - 1][i] + (new[q - 1][i] - row[q - 1][i]) / f for i in range(4)])
        row = new
    return tuple(row[-1])


def integrate(prec: int, t_end: int, y0=None, macro_k: int = 6, m: int = 16, save_k: int = SAVE_K):
    """Order-2m extrapolation with macro step 2**-macro_k, from t = 0 to t_end.

    Returns the same structure as dp.integrate: a list of states sampled every
    2**-save_k time units.
    """
    ctx = gmpy2.get_context()
    ctx.precision = prec
    ctx.round = gmpy2.RoundToNearest
    two = mpfr(2)
    H = mpfr(1) / (1 << macro_k)
    if y0 is None:
        half_pi = gmpy2.const_pi() / 2
        y = (half_pi, +half_pi, mpfr(0), mpfr(0))
    else:
        y = tuple(mpfr(v) for v in y0)
    out = [y]
    for _ in range(t_end << save_k):
        for _ in range(1 << (macro_k - save_k)):
            y = macro_step(y, H, m, two)
        out.append(y)
    return out
