"""The short route through the project, with hardware arithmetic only.

Needs Python with NumPy and Matplotlib and no multiple-precision library.
Double precision at h = 2**-11 is the reference. It follows the pendulum to
about t = 100, so it can judge single precision at every step and double
precision at steps down to 2**-9.

  1. double precision, k = 4..9: horizon against k, a fitted line, and lambda
  2. the growth G(t) of a perturbation of 1e-13, and the horizons of item 1
     predicted from G and one constant fitted at k = 8
  3. single precision, k = 4..14 (4..17 with --full): the best step, once
     with NumPy's single-precision sine and cosine and once with both
     evaluated in double precision and cast to float32
  4. single against double precision at the same step: the horizon predicted
     from five time units of early error
  5. energy error and position error of one double-precision run
  6. a control on a regular orbit (release from rest at 30 degrees), where the
     running maximum of the error grows as a power of t

Usage:  python classroom.py [--predict | --full | --replot]
Use --predict to print the two forecasts without running either test step.
Writes data/classroom.json and figures/classroom.pdf (and .png).
Use --replot to reuse the saved sweeps and recompute the two lower panels.
A few minutes, or about 15 minutes with --full.
In the first panel the circles are measured and the crosses are predicted.
"""

from __future__ import annotations

import json
import math
import argparse
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAVE_K = 4
T_END = 160
THRESHOLD = 1e-2
DELTA = 1e-13


def run(k, t_end, y0, single=False):
    """RK4 with step 2**-k. Returns the states every 2**-SAVE_K time units.
    single=True uses NumPy's float32 sine and cosine. single="rounded" computes
    them in double precision and rounds the result to float32."""
    if single == "rounded":
        F = np.float32
        sin = lambda x: F(math.sin(float(x)))
        cos = lambda x: F(math.cos(float(x)))
    elif single:
        F = np.float32
        sin, cos = np.sin, np.cos
    else:
        F = float
        sin, cos = math.sin, math.cos
    two, half = F(2), F(0.5)
    h = F(2.0 ** -k)
    h2, h6 = h * half, h / F(6)
    t1, t2, w1, w2 = (F(v) for v in y0)

    def acc(t1, t2, w1, w2):
        d = t2 - t1
        s, c = sin(d), cos(d)
        s1, s2 = sin(t1), sin(t2)
        den = two - c * c
        return ((w1 * w1 * s * c + s2 * c + w2 * w2 * s - two * s1) / den,
                (-w2 * w2 * s * c + two * (s1 * c - w1 * w1 * s - s2)) / den)

    out = [(float(t1), float(t2), float(w1), float(w2))]
    for _ in range(t_end << SAVE_K):
        for _ in range(1 << (k - SAVE_K)):
            a1, a2 = acc(t1, t2, w1, w2)
            u1, u2 = w1 + h2 * a1, w2 + h2 * a2
            b1, b2 = acc(t1 + h2 * w1, t2 + h2 * w2, u1, u2)
            v1, v2 = w1 + h2 * b1, w2 + h2 * b2
            c1, c2 = acc(t1 + h2 * u1, t2 + h2 * u2, v1, v2)
            x1, x2 = w1 + h * c1, w2 + h * c2
            d1, d2 = acc(t1 + h * v1, t2 + h * v2, x1, x2)
            t1, t2, w1, w2 = (t1 + h6 * (w1 + two * (u1 + v1) + x1),
                              t2 + h6 * (w2 + two * (u2 + v2) + x2),
                              w1 + h6 * (a1 + two * (b1 + c1) + d1),
                              w2 + h6 * (a2 + two * (b2 + c2) + d2))
        out.append((float(t1), float(t2), float(w1), float(w2)))
    return np.array(out)


def bob_distance(a, b):
    dx = (np.sin(a[:, 0]) + np.sin(a[:, 1])) - (np.sin(b[:, 0]) + np.sin(b[:, 1]))
    dy = (np.cos(a[:, 0]) + np.cos(a[:, 1])) - (np.cos(b[:, 0]) + np.cos(b[:, 1]))
    return np.hypot(dx, dy)


def horizon(d):
    hit = np.flatnonzero(d >= THRESHOLD)
    return float(hit[0]) * 2.0 ** -SAVE_K if hit.size else float("nan")


def first_time(t, cond):
    hit = np.flatnonzero(cond)
    return float(t[hit[0]]) if hit.size else float("nan")


def energy(y):
    t1, t2, w1, w2 = y.T
    return w1 * w1 + w2 * w2 / 2 + w1 * w2 * np.cos(t1 - t2) - 2 * np.cos(t1) - np.cos(t2)


def single_horizons(ks, y0, ref):
    Ts = [horizon(bob_distance(run(k, T_END, y0, single=True), ref)) for k in ks]
    Tr = [horizon(bob_distance(run(k, T_END, y0, single="rounded"), ref)) for k in ks]
    return Ts, Tr


def predict_steps(t, y0, ref, kd):
    d8 = bob_distance(run(8, T_END, y0), ref)
    yp = (y0[0] + DELTA, y0[1], 0.0, 0.0)
    logG = np.log10(np.maximum(bob_distance(run(11, T_END, yp), ref), 1e-300))
    L2 = math.log10(2.0)
    # Fit at k = 8 only, reserving both adjacent steps for comparison.
    logd8 = np.log10(np.maximum(d8, 1e-300))
    m = (t > 30) & (np.maximum.accumulate(logd8) < -3) & (np.maximum.accumulate(logG) < -3)
    logA = float(np.median(logd8[m] + 4 * 8 * L2 - logG[m]))
    Tpred = [first_time(t, logG + logA - 4 * k * L2 >= -2.0) for k in kd]

    return logA, Tpred, d8


def sweeps(full, t, y0, ref):
    kd = list(range(4, 10))
    logA, Tpred, d8 = predict_steps(t, y0, ref, kd)
    Td = [horizon(d8 if k == 8 else bob_distance(run(k, T_END, y0), ref)) for k in kd]
    slope, _ = np.polyfit(kd, Td, 1)
    slope79, _ = np.polyfit(kd[3:], Td[3:], 1)
    yp = (y0[0] + DELTA, y0[1], 0.0, 0.0)
    ks = list(range(4, 18 if full else 15))
    Ts, Tr = single_horizons(ks, y0, ref)
    # Compare both functions on theta1, theta2 and their difference at saved
    # times. This sample includes cos(theta1) and cos(theta2), unused by RK4.
    ang = run(7, T_END, y0, single="rounded")[:, :2].astype(np.float32)
    ang = np.concatenate([ang[:, 0], ang[:, 1], ang[:, 1] - ang[:, 0]])
    cast_s = np.array([math.sin(float(x)) for x in ang]).astype(np.float32)
    cast_c = np.array([math.cos(float(x)) for x in ang]).astype(np.float32)
    mismatch = float((np.mean(np.sin(ang) != cast_s) + np.mean(np.cos(ang) != cast_c)) / 2)

    # single against double at the same step: rounding only. The amplitude is
    # read over 5 time units from the later of t = 30 and the first time the
    # error reaches 1e-6, and the growth curve is that of the same discrete orbit.
    early = []
    for k in (8, 10, 12):
        base = run(k, T_END, y0)
        gk = np.log10(np.maximum(bob_distance(run(k, T_END, yp), base), 1e-300))
        c = np.log10(np.maximum(bob_distance(run(k, T_END, y0, single=True), base), 1e-300))
        t0e = max(first_time(t, c >= -6.0), 30.0)
        m = (t >= t0e) & (t < t0e + 5.0)
        a = np.median(c[m] - gk[m])
        predicted = first_time(t, gk + a >= -2.0)
        Tm = first_time(t, c >= -2.0)
        if not t0e + 5.0 < Tm:
            raise ValueError(f"Calibration must end before the crossing at k={k}")
        early.append({"k": k, "read_from": t0e, "measured": Tm, "predicted": predicted})

    return {
        "double": {"k": kd, "horizon": Td, "slope": float(slope),
                   "lambda": float(4 * math.log(2) / slope),
                   "lambda_k7_9": float(4 * math.log(2) / slope79)},
        "growth": {"delta": DELTA, "log10_A": logA, "k": kd, "predicted": Tpred,
                   "max_miss_k7_9": float(np.max(np.abs(np.array(Tpred[3:]) - np.array(Td[3:])))),
                   "max_miss": float(np.max(np.abs(np.array(Tpred) - np.array(Td))))},
        "early": early,
        "single": {"k": ks, "horizon": Ts, "best_k": ks[int(np.nanargmax(Ts))], "best_T": float(np.nanmax(Ts))},
        "single_rounded": {"k": ks, "horizon": Tr, "best_k": ks[int(np.nanargmax(Tr))],
                           "best_T": float(np.nanmax(Tr)), "numpy_mismatch_rate": mismatch,
                           "numpy": np.__version__},
    }


def main(full, replot=False, predict=False):
    t0 = time.perf_counter()
    y0 = (math.pi / 2, math.pi / 2, 0.0, 0.0)
    t = np.arange((T_END << SAVE_K) + 1) * 2.0 ** -SAVE_K
    ref = run(11, T_END, y0)
    if predict:
        steps = (7, 9)
        _, times, _ = predict_steps(t, y0, ref, steps)
        for k, value in zip(steps, times):
            print(f"k = {k}, predicted horizon = {value:g}")
        return
    results = ROOT / "data" / "classroom.json"
    out = json.loads(results.read_text()) if replot else sweeps(full, t, y0, ref)

    y10 = run(10, T_END, y0)
    d10 = bob_distance(y10, ref)
    dE = np.abs(energy(y10) - energy(y10)[0])

    # control: a regular orbit, where the error should grow as a power of t
    yr = (math.pi / 6, math.pi / 6, 0.0, 0.0)
    T_REG = 1000
    tr = np.arange((T_REG << SAVE_K) + 1) * 2.0 ** -SAVE_K
    reg_ref = run(10, T_REG, yr)
    dreg = bob_distance(run(6, T_REG, yr), reg_ref)
    peak = np.maximum.accumulate(dreg)
    m = tr >= 10
    power = float(np.polyfit(np.log(tr[m]), np.log(peak[m]), 1)[0])

    if not replot:
        out["energy"] = {"max_dE_double_k10": float(dE.max()), "horizon_double_k10": horizon(d10)}
        out["regular"] = {"release_deg": 30, "t_end": T_REG, "k": 6, "k_ref": 10,
                          "error_at_end": float(peak[-1]), "power_of_t": power}
        out["seconds"] = time.perf_counter() - t0
        results.parent.mkdir(exist_ok=True)
        results.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(2, 2, figsize=(6.69, 4.6))
    kd, Td = out["double"]["k"], out["double"]["horizon"]
    slope, icpt = np.polyfit(kd, Td, 1)
    Tpred = out["growth"]["predicted"]
    a = ax[0, 0]
    a.plot(kd, Td, "o", mfc="w", color="k")
    a.plot(kd, slope * np.array(kd) + icpt, "-", color="0.4")
    a.plot(kd, Tpred, "x", color="k", ms=5)
    a.set_xlabel(r"$k=\log_2(1/h)$"); a.set_ylabel(r"horizon $T$")
    a.set_title(rf"double precision, $\lambda={out['double']['lambda']:.2f}$", fontsize=8)
    a = ax[0, 1]
    ks, Ts = out["single"]["k"], out["single"]["horizon"]
    Tr = out["single_rounded"]["horizon"]
    a.plot(ks, Ts, "s-", mfc="w", color="k", lw=0.8, label="NumPy float32 sin and cos")
    a.plot(ks, Tr, "^--", mfc="w", color="0.4", lw=0.8, label="double sin and cos cast to float32")
    a.legend(frameon=False, fontsize=6)
    a.set_xlabel(r"$k=\log_2(1/h)$"); a.set_ylabel(r"horizon $T$")
    a.set_title("single precision", fontsize=8)
    a = ax[1, 0]
    a.semilogy(t, np.maximum(d10, 1e-17), "-", color="k", label="position error $d$")
    a.semilogy(t, np.maximum(dE, 1e-17), "--", color="0.4", label=r"energy error")
    a.set_xlabel(r"time $t$"); a.legend(frameon=False)
    a.set_title(r"double precision, $h=2^{-10}$", fontsize=8)
    a = ax[1, 1]
    a.loglog(tr[1:], np.maximum(dreg[1:], 1e-17), "-", color="0.6", lw=0.5)
    a.loglog(tr[1:], peak[1:], "-", color="k")
    a.set_xlabel(r"time $t$"); a.set_ylabel(r"$d$")
    a.set_title(rf"regular orbit, running maximum $\propto t^{{{power:.2f}}}$", fontsize=8)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "classroom.pdf")
    fig.savefig(ROOT / "figures" / "classroom.png", dpi=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--predict", action="store_true")
    modes.add_argument("--full", action="store_true")
    modes.add_argument("--replot", action="store_true")
    main(**vars(parser.parse_args()))
