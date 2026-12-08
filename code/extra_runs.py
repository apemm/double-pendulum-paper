"""Runs for the checks of the reference and of the growth curve.

(1) Two runs of the extrapolation integrator of gbs.py from the release of the
    paper, with macro steps 2**-6 and 2**-7, in 320-bit arithmetic. Their
    agreement measures the error of this independent reference.
(2) The same integrator from perturbed releases, one for each of several
    directions of a perturbation of size 2**-170. These follow the true orbit,
    so their separation from run (1) is the growth of a perturbation of the
    true orbit, and it is recorded to t = 240.
(3) RK4 runs at 237 bits and h = 2**-8, 2**-12 and 2**-16 from a release with
    theta1 perturbed by 2**-170. Their separation from the unperturbed runs of
    the precision sweep is the growth of a perturbation of each discrete orbit.

Usage:  python extra_runs.py [n_workers]
"""

from __future__ import annotations

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
T_LONG = 240
P_GBS = 320
PERTURB_EXP = 170

# name: coefficients of the perturbation in (theta1, theta2, omega1, omega2)
DIRECTIONS = {
    "th1": (1, 0, 0, 0),
    "th2": (0, 1, 0, 0),
    "anti": (1, -1, 0, 0),
    "om1": (0, 0, 1, 0),
    "om2": (0, 0, 0, 1),
    "mix": (3, -2, 1, 2),
}


def jobs():
    out = [("gbs", 6, None), ("gbs", 7, None)]
    out += [("gbs", 6, name) for name in DIRECTIONS]
    out += [("rk4", k, "th1") for k in (16, 12, 8)]
    return out


def tag(job):
    kind, k, name = job
    base = f"x_{kind}_k{k:02d}_T{T_LONG}"
    return base if name is None else f"{base}_{name}"


def release(prec, name):
    import gmpy2
    from gmpy2 import mpfr
    gmpy2.get_context().precision = prec
    half_pi = gmpy2.const_pi() / 2
    y0 = [half_pi, +half_pi, mpfr(0), mpfr(0)]
    if name is not None:
        eps = mpfr(1) / (mpfr(2) ** PERTURB_EXP)
        y0 = [v + c * eps for v, c in zip(y0, DIRECTIONS[name])]
    return y0


def run(job):
    import dp
    import gbs
    import runs
    kind, k, name = job
    path = RAW / f"{tag(job)}.pkl"
    if path.exists():
        return tag(job), 0.0
    t0 = time.perf_counter()
    if kind == "gbs":
        # the release is formed at 237 bits, as in the RK4 runs, so both
        # methods start from the same state
        y0 = release(runs.P_REF, name)
        traj = gbs.integrate(P_GBS, T_LONG, y0=y0, macro_k=k)
    else:
        traj = dp.integrate(runs.P_REF, k, T_LONG, y0=release(runs.P_REF, name))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"kind": kind, "k": k, "name": name, "t_end": T_LONG, "traj": traj}, fh)
    tmp.replace(path)
    return tag(job), time.perf_counter() - t0


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    todo = [j for j in jobs() if not (RAW / f"{tag(j)}.pkl").exists()]
    print(f"{len(todo)} jobs on {workers} workers", flush=True)
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        for name, secs in pool.imap_unordered(run, todo):
            print(f"{time.perf_counter() - t0:8.0f}s  {name}  ({secs:.0f}s)", flush=True)
    print("done", flush=True)
