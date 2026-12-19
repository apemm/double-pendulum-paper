"""Checks of the reference, of the growth curve and of the error model.

Reads the trajectories written by runs.py and extra_runs.py and the curves in
data/analysis.npz. Writes data/checks.json (numbers) and data/growth.npz
(curves used by figures.py).

  reference   the RK4 reference (h = 2**-18) against the extrapolation
              integrator; horizons read against either
  nested      ratio and direction of the differences of runs at nested steps
  growth      separation of perturbed pairs on the true orbit, for several
              directions, seen by the lower bob and by the state norm
  truncation  horizons predicted from the growth curve and one constant
  step_heldout leave each test step out, with calibration ending at 40, 50 or 60
  rounding    the same for the precision sweeps, on each discrete orbit
  gamma       exponent of the step in the rounding amplitude
  heldout     the step sweeps at working precisions predicted from the other
              two experiments, with the target precision left out
  thresholds  fitted rates at four thresholds

Usage:  python checks.py
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import gmpy2
import numpy as np
from gmpy2 import mpfr, sin, cos

import extra_runs
import runs
from analysis import (K_FIT, LN2, RAW, ROOT, THRESHOLDS, T_WIN, horizon, linfit, load,
                      log10_bob_distance, log10_state_distance)

L2 = float(np.log10(2.0))
LOG_EPS = -2.0
EARLY_LEVEL = -6.0
EARLY_SPAN = 5.0
WORKING = (24, 32, 40, 53, 64)
P_CAL = (24, 28, 32, 36, 40, 48, 53, 64, 80)


def xload(kind, k, name=None):
    with open(RAW / f"{extra_runs.tag((kind, k, name))}.pkl", "rb") as fh:
        return pickle.load(fh)["traj"]


def bob_vectors(a, b, idx):
    """Difference of the lower-bob positions of two trajectories, as doubles
    after taking the difference at 320 bits, at the saved indices idx."""
    gmpy2.get_context().precision = 320
    out = []
    for i in idx:
        a1, a2, b1, b2 = mpfr(a[i][0]), mpfr(a[i][1]), mpfr(b[i][0]), mpfr(b[i][1])
        dx = (sin(a1) + sin(a2)) - (sin(b1) + sin(b2))
        dy = (cos(a1) + cos(a2)) - (cos(b1) + cos(b2))
        out.append((float(dx), float(dy)))
    return np.array(out)


def first_crossing(t, curve, level):
    hit = np.flatnonzero(curve >= level)
    return float(t[hit[0]]) if hit.size else float("nan")


def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


def main():
    A = np.load(ROOT / "data" / "analysis.npz")
    S = json.loads((ROOT / "data" / "summary.json").read_text())
    C, G = {}, {}
    dt = 2.0 ** -4

    gA, gB = xload("gbs", 6), xload("gbs", 7)
    ref18 = load("h", runs.P_REF, runs.K_REF, runs.T_MAIN)
    tl = np.arange(len(gA)) * dt
    t = np.arange(len(ref18)) * dt
    G["t_long"], G["t_main"] = tl, t
    n160 = len(t)

    # ---------------------------------------------------------- reference
    ab = log10_bob_distance(gA, gB)
    e18 = log10_bob_distance(ref18, gA)
    G["ref18_error"] = e18
    ks = list(range(4, runs.K_REF))
    trajs = {k: load("h", runs.P_REF, k, runs.T_MAIN) for k in ks}
    hz_g = {str(th): [] for th in THRESHOLDS}
    err = {}
    for k in ks:
        err[k] = log10_bob_distance(trajs[k], gA)
        G[f"g_p237_k{k:02d}"] = err[k]
        for th in THRESHOLDS:
            hz_g[str(th)].append(horizon(t, err[k], th))
    old = S["step_sweep"]["horizon"]
    change = {th: (np.array(hz_g[th]) - np.array(old[th])).tolist() for th in hz_g}
    # separation from the RK4 reference as a fraction of the true error, while
    # the run is below the threshold
    frac = {}
    for k in (14, 15, 16, 17):
        m = (t > 5) & (np.maximum.accumulate(err[k]) < LOG_EPS)
        frac[str(k)] = {"median": float(np.median(10 ** (A[f"h_p237_k{k:02d}"][m] - err[k][m]))),
                        "max_dev": float(np.max(np.abs(10 ** (A[f"h_p237_k{k:02d}"][m] - err[k][m]) - 1)))}
    mixed_change = 0.0
    mixed_g = {}
    for p in WORKING:
        hp = [horizon(t, log10_bob_distance(load("h", p, k, runs.T_MAIN), gA), 1e-2) for k in range(4, 18)]
        mixed_g[str(p)] = hp
        mixed_change = max(mixed_change, float(np.nanmax(np.abs(np.array(hp) - np.array(S["mixed"][str(p)]["horizon"])))))
    C["reference"] = {
        "gbs_agreement_log10_max_to_160": float(np.max(ab[:n160][np.isfinite(ab[:n160])])),
        "gbs_agreement_log10_max_to_240": float(np.max(ab[np.isfinite(ab)])),
        "ref18_error_at_143": float(10 ** e18[int(143 / dt)]),
        "ref18_error_at_last": float(10**e18[int(round(hz_g["0.01"][-1] / dt))]),
        "ref18_error_at_148": float(10 ** e18[int(148 / dt)]),
        "ref18_horizon": horizon(t, e18, 1e-2),
        "k": ks, "horizon_vs_gbs": hz_g, "change": change,
        "max_change_k_le_16": float(max(np.max(np.abs(np.array(v)[:13])) for v in change.values())),
        "change_k17": {th: change[th][13] for th in change},
        "fraction_of_true_error": frac,
        "mixed_max_change": mixed_change,
    }

    # ------------------------------------------------------------- nested
    nested = {}
    for k in range(10, 17):
        Tk = horizon(t, err[k], 1e-2)
        m = (t >= Tk - 20) & (t < Tk)
        ratio = (err[k][m] - err[k + 1][m]) / L2
        idx = np.flatnonzero((t >= Tk - 20) & (t <= Tk))
        v1 = bob_vectors(trajs[k], trajs[k + 1], idx)
        v2 = bob_vectors(trajs[k + 1], trajs[k + 2] if k + 2 < runs.K_REF else ref18, idx)
        n1, n2 = np.linalg.norm(v1, axis=1), np.linalg.norm(v2, axis=1)
        cosang = np.sum(v1 * v2, axis=1) / (n1 * n2)
        nested[str(k)] = {"median_log2_ratio": float(np.median(ratio)),
                          "min": float(ratio.min()), "max": float(ratio.max()),
                          "min_cos": float(np.min(cosang)), "crossing": Tk,
                          "crossing_log2_ratio": float(np.log2(n1[-1]/n2[-1])),
                          "crossing_cos": float(cosang[-1])}
    C["nested"] = nested
    C["nested_summary"] = {
        "median_lo": min(v["median_log2_ratio"] for v in nested.values()),
        "median_hi": max(v["median_log2_ratio"] for v in nested.values()),
        "min": min(v["min"] for v in nested.values()),
        "max": max(v["max"] for v in nested.values()),
        "min_cos": min(v["min_cos"] for v in nested.values()),
        "crossing_cos": min(v["crossing_cos"] for v in nested.values()),
        "crossing_lo": min(v["crossing_log2_ratio"] for v in nested.values()),
        "crossing_hi": max(v["crossing_log2_ratio"] for v in nested.values())}

    # ------------------------------------------------------------- growth
    growth = {}
    for name in extra_runs.DIRECTIONS:
        pert = xload("gbs", 6, name)
        b = log10_bob_distance(pert, gA)
        s = log10_state_distance(pert, gA)
        G[f"bob_{name}"], G[f"state_{name}"] = b, s
        ln_b, ln_s = b * np.log(10), s * np.log(10)
        m = (tl > T_WIN[0]) & (tl <= 160) & np.isfinite(ln_b)
        m2 = (tl > T_WIN[0]) & np.isfinite(ln_b)
        gap = (b - s)[(tl > 5) & np.isfinite(b)]
        growth[name] = {
            "rate_bob_30_160": linfit(tl[m], ln_b[m])[0],
            "rate_state_30_160": linfit(tl[m], ln_s[m])[0],
            "rate_bob_30_240": linfit(tl[m2], ln_b[m2])[0],
            "rate_state_30_240": linfit(tl[m2], ln_s[m2])[0],
            "bob_at_0": float(b[0]), "bob_at_1": float(b[int(1 / dt)]),
            "state_at_0": float(s[0]), "state_at_1": float(s[int(1 / dt)]),
            "bob_minus_state_median_dex": float(np.median(gap)),
            "bob_minus_state_min_dex": float(np.min(gap)),
            "total_growth_dex_to_160": float(s[n160 - 1] - s[0]),
        }
    C["growth"] = growth
    chaotic = [n for n in growth if n != "om1"]
    C["growth_summary"] = {
        "rate_bob_lo": min(growth[n]["rate_bob_30_160"] for n in chaotic),
        "rate_bob_hi": max(growth[n]["rate_bob_30_160"] for n in chaotic),
        "rate_state_lo": min(growth[n]["rate_state_30_160"] for n in chaotic),
        "rate_state_hi": max(growth[n]["rate_state_30_160"] for n in chaotic),
        "rate_bob_240_lo": min(growth[n]["rate_bob_30_240"] for n in chaotic),
        "rate_bob_240_hi": max(growth[n]["rate_bob_30_240"] for n in chaotic)}
    # the perturbed pair of the first submission (RK4, h = 2**-14) against the
    # pair on the true orbit, both as state norms
    dd = A["ly_c0"] - G["state_th1"][:n160]
    T14 = horizon(t, err[14], 1e-2)
    C["old_pair"] = {"T14": T14,
                     "max_dex_before": float(np.max(np.abs(dd[(t > 1) & (t <= T14)]))),
                     "max_dex_after": float(np.max(np.abs(dd[t > T14])))}

    for k in (8, 12, 16):
        base = load("p", runs.P_REF, k, runs.T_PREC)
        G[f"bob_disc_k{k:02d}"] = log10_bob_distance(xload("rk4", k, "th1"), base)
    evaluate_model(A, S, G, C)


def refit_model(S, A):
    """Repeat the model tests without the uncompressed trajectories."""
    with np.load(ROOT / "data" / "growth.npz") as archive:
        G = dict(archive)
    C = json.loads((ROOT / "data" / "checks.json").read_text())
    evaluate_model(A, S, G, C)


def omit_steps(t, G, log_d, cutoff):
    """Fit on other step sizes using only the early part of each curve."""
    offsets = {}
    for k in range(8, 17):
        d = log_d[k]
        use = (t > 30) & (t < cutoff) & (np.maximum.accumulate(d) < -3)
        offsets[k] = float(np.median(d[use] + 4*k*L2 - G[use]))
    tests = []
    for k in range(9, 18):
        a = float(np.median([v for j, v in offsets.items() if j != k]))
        pred = first_crossing(t, G + a - 4*k*L2, LOG_EPS)
        obs = first_crossing(t, log_d[k], LOG_EPS)
        tests.append(dict(k=k, log10_A=a, predicted=pred, measured=obs, error=pred-obs))
    errors = np.array([q["error"] for q in tests])
    if not np.isfinite(errors).all():
        raise ValueError("A held-out horizon was not observed")
    return dict(tests=tests, max_abs=float(np.max(np.abs(errors))), rms=rms(errors))


def early_reading(t, c, g):
    """Issue a prediction only after five full units below threshold."""
    hit = first_crossing(t, c, EARLY_LEVEL)
    if not np.isfinite(hit):
        return None
    start = max(hit, T_WIN[0])
    issue = start + EARLY_SPAN
    if issue > t[-1] or np.any(c[t <= issue] >= LOG_EPS):
        return None
    window = (t >= start) & (t < issue)
    a = float(np.median(c[window] - g[window]))
    return start, issue, a, first_crossing(t, g + a, LOG_EPS)


def evaluate_model(A, S, G, C):
    t = G["t_main"]
    n160, dt = len(t), t[1] - t[0]
    hz_g = C["reference"]["horizon_vs_gbs"]
    err = {k: G[f"g_p237_k{k:02d}"] for k in range(4, 18)}
    T14 = horizon(t, err[14], 1e-2)
    chaotic = [name for name in C["growth"] if name != "om1"]
    main_err = {k: A[f"h_p237_k{k:02d}"] for k in range(8, 18)}
    C["step_heldout"] = {str(stop): omit_steps(t, G["bob_th1"][:n160], main_err, stop)
                         for stop in (40, 50, 60)}

    def net(curve, lo, hi):
        i, j = int(round(lo / dt)), int(round(hi / dt))
        return float((curve[j] - curve[i]) * np.log(10) / (hi - lo))

    # --------------------------------------------------------- truncation
    trunc = {}
    kk = np.arange(4, 18)
    for obs in ("bob", "state"):
        g = G[f"{obs}_th1"][:n160]
        unsat = (t > 30) & (t < T14)
        resid = []
        offs_k = []
        for k in range(8, 17):
            m = unsat & (np.maximum.accumulate(err[k]) < -3)
            r = err[k][m] + 4 * k * L2 - g[m]
            offs_k.append(np.median(r))
            resid.append(r)
        a_const = float(np.median(offs_k))
        scatter = rms(np.concatenate(resid) - a_const)
        pred = {}
        for th in THRESHOLDS:
            pred[str(th)] = [first_crossing(t, g + a_const - 4 * k * L2, np.log10(th)) for k in kk]
        miss = {th: (np.array(pred[th]) - np.array(hz_g[th])) for th in pred}
        trunc[obs] = {
            "log10_A": a_const, "scatter_dex": scatter, "predicted": pred,
            "max_miss_k9_17": {th: float(np.nanmax(np.abs(miss[th][5:]))) for th in miss},
            "rms_miss_k9_17": {th: rms(miss[th][5:][np.isfinite(miss[th][5:])]) for th in miss},
            "max_miss_k7_17": {th: float(np.nanmax(np.abs(miss[th][3:]))) for th in miss},
        }
        if obs == "bob":
            kc = np.linspace(4, 17.6, 700)
            G["stair_k"] = kc
            G["stair_T"] = np.array([first_crossing(t, g + a_const - 4 * x * L2, LOG_EPS) for x in kc])
    C["truncation"] = trunc
    log10_A = trunc["bob"]["log10_A"]

    # ----------------------------------------------------------- rounding
    tp = A["t_prec"]
    rounding, amp = {}, {}
    for k in (8, 12, 16):
        gk = G[f"bob_disc_k{k:02d}"]
        own, follow, lead, ps, issued = [], [], [], [], []
        skipped, censored = [], []
        sweep = S["precision_sweep"][str(k)]
        Tm = dict(zip(sweep["p"], sweep["horizon"]["0.01"]))
        for p in sweep["p"]:
            c = A[f"p_p{p:03d}_k{k:02d}"]
            reading = early_reading(tp, c, gk)
            if not np.isfinite(Tm[p]):
                censored.append(p)
                continue
            if Tm[p] <= T_WIN[0]:
                continue
            if reading is None:
                skipped.append(p)
                continue
            start, issue, a, predicted = reading
            if not issue < predicted <= tp[-1]:
                raise ValueError(f"No future prediction for k={k}, p={p}")
            ps.append(p)
            issued.append(issue)
            amp[(k, p)] = a
            m2 = (tp >= start) & (tp < Tm[p])
            follow.append(rms(c[m2] - gk[m2] - a))
            own.append(predicted - Tm[p])
            lead.append(Tm[p] - issue)
        b = float(np.mean([amp[(k, p)] + p * L2 for p in ps]))
        law = [amp[(k, p)] + p * L2 - b for p in ps]
        one = [first_crossing(tp, gk + b - p * L2, LOG_EPS) - Tm[p] for p in ps]
        rounding[str(k)] = {
            "p": ps, "measured": [Tm[p] for p in ps],
            "log10_amplitude": [amp[(k, p)] for p in ps],
            "follow_rms_dex_median": float(np.median(follow)), "follow_rms_dex_max": float(np.max(follow)),
            "own_amplitude_miss": own, "own_rms": rms(own), "own_max": float(np.max(np.abs(own))),
            "lead_time": lead, "issue_time": issued,
            "incomplete_window_p": skipped, "censored_p": censored,
            "one_censored_p": [p for p, e in zip(ps, one) if not np.isfinite(e)],
            "law_scatter_dex": float(np.std(law, ddof=1)), "law_max_dex": float(np.max(np.abs(law))),
            "one_constant_miss": one, "one_rms": rms(np.array(one)[np.isfinite(one)]),
            "one_max": float(np.nanmax(np.abs(one))),
            "log10_B_k": b,
        }
        if k == 12:
            pc = np.linspace(20, 100, 700)
            G["stair_p"] = pc
            G["stair_Tp"] = np.array([first_crossing(tp, gk + b - x * L2, LOG_EPS) for x in pc])
        # growth of the discrete orbit against that of the true orbit
        dg = gk - G["bob_th1"]
        Tk = horizon(t, err[k], 1e-2)
        rounding[str(k)]["T_orbit"] = Tk
        rounding[str(k)]["disc_vs_true_max_dex_before"] = float(np.max(np.abs(dg[(tp > 1) & (tp <= Tk) & np.isfinite(dg)])))
    C["rounding"] = rounding
    R = rounding.values()
    C["rounding_summary"] = {
        "follow_median_dex": float(np.median([v["follow_rms_dex_median"] for v in R])),
        "follow_max_dex": max(v["follow_rms_dex_max"] for v in R),
        "own_max": max(v["own_max"] for v in R), "own_rms_max": max(v["own_rms"] for v in R),
        "lead_median": float(np.median([x for v in R for x in v["lead_time"]])),
        "lead_max": max(x for v in R for x in v["lead_time"]),
        "n_runs": sum(len(v["p"]) for v in R),
        "law_scatter_lo": min(v["law_scatter_dex"] for v in R), "law_scatter_hi": max(v["law_scatter_dex"] for v in R),
        "one_rms_lo": min(v["one_rms"] for v in R), "one_rms_hi": max(v["one_rms"] for v in R),
        "one_n": sum(len(v["p"]) - len(v["one_censored_p"]) for v in R),
        "one_max": max(v["one_max"] for v in R)}

    # -------------------------------------------------------------- gamma
    def fit_gamma(pairs):
        X = np.array([[1.0, k * L2] for k, p in pairs])
        y = np.array([amp[(k, p)] + p * L2 for k, p in pairs])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(coef[0]), float(coef[1]), float(np.std(y - X @ coef, ddof=2))

    pairs = [(k, p) for k in (8, 12, 16) for p in P_CAL if (k, p) in amp]
    b0, gam, sc = fit_gamma(pairs)
    factors = [10**abs(amp[k, p] + p*L2 - b0 - gam*k*L2) for k, p in pairs]
    two = {}
    for ka, kb in ((8, 12), (12, 16), (8, 16)):
        g2 = [(amp[(kb, p)] - amp[(ka, p)]) / ((kb - ka) * L2) for p in P_CAL if (ka, p) in amp and (kb, p) in amp]
        two[f"{ka}_{kb}"] = {"min": float(min(g2)), "max": float(max(g2)), "median": float(np.median(g2))}
    C["gamma"] = {"gamma": gam, "log10_B": b0, "scatter_dex": sc, "n": len(pairs), "two_step": two,
                  "above_three": int(np.sum(np.array(factors) > 3)), "max_factor": float(max(factors)),
                  "two_step_min": min(v["min"] for v in two.values()),
                  "two_step_max": max(v["max"] for v in two.values())}

    # ------------------------------------------------------------ heldout
    gt = G["bob_th1"][:n160]

    def predict(p, b, g, quad=False):
        out = []
        for k in kk:
            at = log10_A - 4 * k * L2
            ar = b - p * L2 + g * k * L2
            a = 0.5 * np.log10(10 ** (2 * at) + 10 ** (2 * ar)) if quad else np.log10(10 ** at + 10 ** ar)
            out.append(first_crossing(t, gt + a, LOG_EPS))
        return np.array(out)

    held = {}
    quad_diff = 0.0
    for p in WORKING:
        b, g, _ = fit_gamma([q for q in pairs if q[1] != p])
        pr = predict(p, b, g)
        pq = predict(p, b, g, quad=True)
        quad_diff = max(quad_diff, float(np.nanmax(np.abs(pr - pq))))
        meas = np.array(S["mixed"][str(p)]["horizon"])
        i, j = int(np.nanargmax(pr)), int(np.nanargmax(meas))
        held[str(p)] = {
            "gamma": g, "log10_B": b, "predicted": pr.tolist(), "predicted_quadrature": pq.tolist(),
            "best_k_ties": kk[pr == pr[i]].tolist(), "quad_best_k": int(kk[np.nanargmax(pq)]),
            "pred_best_k": int(kk[i]), "pred_Tmax": float(pr[i]),
            "meas_best_k": int(kk[j]), "meas_Tmax": float(meas[j]),
            "rms": rms(pr - meas), "max": float(np.max(np.abs(pr - meas))),
            "rms_quadrature": rms(pq - meas),
            "k_opt_continuous": float((p + (log10_A - b) / L2 + np.log2(4 / g)) / (4 + g)),
        }
        G[f"held_p{p:03d}"] = pr
    G["held_k"] = kk
    C["heldout"] = held
    C["heldout_summary"] = {
        "best_k_within_one": int(sum(abs(v["pred_best_k"] - v["meas_best_k"]) <= 1 for v in held.values())),
        "best_k_max_diff": int(max(abs(v["pred_best_k"] - v["meas_best_k"]) for v in held.values())),
        "Tmax_miss_min": float(min(abs(v["pred_Tmax"] - v["meas_Tmax"]) for v in held.values())),
        "Tmax_miss_max": float(max(abs(v["pred_Tmax"] - v["meas_Tmax"]) for v in held.values())),
        "rms_lo": float(min(v["rms"] for v in held.values())),
        "rms_hi": float(max(v["rms"] for v in held.values())),
        "gamma_lo": float(min(v["gamma"] for v in held.values())),
        "gamma_hi": float(max(v["gamma"] for v in held.values())),
        "sum_vs_quadrature_max": quad_diff}

    # --------------------------------------------------------- thresholds
    thr = {"step": S["fits"]["step_by_threshold"], "precision": {}, "precision_fixed": {}}
    for kfix, d in S["precision_sweep"].items():
        p = np.array(d["p"])
        thr["precision"][kfix] = {}
        thr["precision_fixed"][kfix] = {}
        fixed = np.isin(p, S["fits"]["precision_by_k"][kfix]["p_used"])
        for th, Tp in d["horizon"].items():
            Tp = np.array(Tp, float)
            m = np.isfinite(Tp) & (Tp > T_WIN[0]) & (Tp <= T_WIN[1])
            thr["precision_fixed"][kfix][th] = LN2 / linfit(p[fixed], Tp[fixed])[0]
            thr["precision"][kfix][th] = LN2 / linfit(p[m], Tp[m])[0] if m.sum() > 2 else float("nan")
    allp = [v for d in thr["precision"].values() for v in d.values() if np.isfinite(v)]
    thr["precision_lo"], thr["precision_hi"] = min(allp), max(allp)
    # the precision fit at h = 2**-12 with the window extended to the longer record
    d12 = S["precision_sweep"]["12"]
    Tp = np.array(d12["horizon"]["0.01"], float)
    m = np.isfinite(Tp) & (Tp > T_WIN[0])
    sl, _, se = linfit(np.array(d12["p"])[m], Tp[m])
    thr["precision_k12_to_240"] = {"p": np.array(d12["p"])[m].tolist(), "lambda": LN2 / sl, "se": LN2 / sl ** 2 * se}
    C["thresholds"] = thr

    # net growth of the lower-bob separation over the windows of the two fits
    k = np.array(S["step_sweep"]["k"])
    Tk = np.array(S["step_sweep"]["horizon"]["0.01"])
    sel = np.isin(k, K_FIT)
    Tp12 = np.array(d12["horizon"]["0.01"], float)
    pm = np.isfinite(Tp12) & (Tp12 > T_WIN[0]) & (Tp12 <= T_WIN[1])
    win = {}
    for name in chaotic:
        b = G[f"bob_{name}"]
        win[name] = {"step": net(b, Tk[sel].min(), Tk[sel].max()),
                     "precision": net(b, Tp12[pm].min(), Tp12[pm].max()),
                     "halfA": net(b, Tk[(k >= 7) & (k <= 11)].min(), Tk[(k >= 7) & (k <= 11)].max()),
                     "halfB": net(b, Tk[(k >= 12) & (k <= 16)].min(), Tk[(k >= 12) & (k <= 16)].max())}
    win["precision_discrete_k12"] = net(G["bob_disc_k12"], Tp12[pm].min(), Tp12[pm].max())
    C["windows"] = win
    C["direct_by_threshold"] = {}
    for th, values in S["step_sweep"]["horizon"].items():
        lo, hi = np.array(values)[sel][[0, -1]]
        C["direct_by_threshold"][th] = {name: net(G[f"bob_{name}"], lo, hi) for name in chaotic}

    np.savez_compressed(ROOT / "data" / "growth.npz", **G)
    (ROOT / "data" / "checks.json").write_text(json.dumps(C, indent=1))
    show = {k: v for k, v in C.items() if k not in ("heldout", "nested")}
    show["reference"] = {k: v for k, v in C["reference"].items() if k not in ("horizon_vs_gbs", "k")}
    for obs in ("bob", "state"):
        show["truncation"][obs] = {k: v for k, v in trunc[obs].items() if k != "predicted"}
    print(json.dumps(show, indent=1))
    for p, v in held.items():
        print(p, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if "predicted" not in a})
    print(json.dumps(C["nested"], indent=1))


if __name__ == "__main__":
    main()
