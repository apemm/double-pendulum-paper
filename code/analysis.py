"""Turn cached trajectories into error curves, horizons and fitted exponents.

Differences between runs are formed with 320-bit arithmetic before anything is
converted to double, because the early separations are of order 1e-70 and would
vanish in a double-precision subtraction.

The error measure is the distance between the lower bobs of two pendulums, in
units of the rod length, so it saturates near the maximum possible value of 4.

With --reduce, write data/analysis.npz and data/summary.json from raw runs.
With --refit, recompute the model checks and numbers.tex from the reduced data.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import gmpy2
import numpy as np
from gmpy2 import mpfr, sin, cos, sqrt, log10

import runs

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LN2 = float(np.log(2.0))
BS, NL = chr(92), chr(10)

THRESHOLDS = (1e-6, 1e-4, 1e-2, 1e-1)
MAIN_THRESHOLD = 1e-2


def load(kind, p, k, t_end, which=None):
    path = RAW / f"{runs.tag((kind, p, k, t_end, which))}.pkl"
    with open(path, "rb") as fh:
        return pickle.load(fh)["traj"]


def log10_bob_distance(a, b):
    """log10 of the lower-bob separation between two trajectories."""
    gmpy2.get_context().precision = 320
    n = min(len(a), len(b))
    out = np.full(n, -np.inf)
    for i in range(n):
        a1, a2 = mpfr(a[i][0]), mpfr(a[i][1])
        b1, b2 = mpfr(b[i][0]), mpfr(b[i][1])
        dx = (sin(a1) + sin(a2)) - (sin(b1) + sin(b2))
        dy = (cos(a1) + cos(a2)) - (cos(b1) + cos(b2))
        d = sqrt(dx * dx + dy * dy)
        if d > 0:
            out[i] = float(log10(d))
    return out


def log10_state_distance(a, b):
    gmpy2.get_context().precision = 320
    n = min(len(a), len(b))
    out = np.full(n, -np.inf)
    for i in range(n):
        s = mpfr(0)
        for u, v in zip(a[i], b[i]):
            e = mpfr(u) - mpfr(v)
            s += e * e
        if s > 0:
            out[i] = float(log10(sqrt(s)))
    return out


def energy_error(traj):
    import dp
    gmpy2.get_context().precision = 320
    e0 = dp.energy(*[mpfr(v) for v in traj[0]])
    return np.array([float(abs(dp.energy(*[mpfr(v) for v in y]) - e0)) for y in traj])


def running_max(a):
    return np.maximum.accumulate(np.where(np.isfinite(a), a, -400.0))


def horizon(t, log10_d, threshold):
    """First time the separation reaches the threshold; nan if it never does."""
    hit = np.flatnonzero(log10_d >= np.log10(threshold))
    return float(t[hit[0]]) if hit.size else float("nan")


def linfit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    n = len(x)
    s2 = float(res[0]) / (n - 2) if n > 2 and res.size else 0.0
    se = float(np.sqrt(s2 / ((x - x.mean()) ** 2).sum())) if n > 2 else float("nan")
    return float(coef[0]), float(coef[1]), se


# Ranges used in the straight-line fits. Coarse steps (k < 7) are left out
# because RK4 is not yet in its asymptotic regime there (the error at fixed time
# follows h**4 only from about k = 7 on); the finest, k = 17, is left out because
# its error is no longer small compared with the reference's (k = 18). The
# precision fits use every horizon in the time window T_WIN: before t = 30 the
# perturbation hardly grows (the slow start from rest, where the lowest
# precisions stall altogether), and after t = 160 the growth of the perturbation
# was not measured.
K_FIT = list(range(7, 17))
T_WIN = (30.0, 160.0)
SLOW_START = T_WIN[0]


def direct_rates(t, curves):
    """Growth rate of the 2**-170 perturbation, as least-squares slopes of ln d
    against t over several windows."""
    out = {}
    for which in (0, 3):
        ln_d = curves[f"ly_c{which}"] * np.log(10.0)
        for lo, hi in ((0, 160), (20, 160), (30, 160), (0, 80), (80, 160)):
            m = (t >= lo) & (t <= hi) & np.isfinite(ln_d)
            slope, _, se = linfit(t[m], ln_d[m])
            out[f"c{which}_{lo}_{hi}"] = {"lambda": slope, "se": se}
    return out


def net_rate(t, ln_d, lo, hi):
    """Net growth rate (ln d(hi) - ln d(lo)) / (hi - lo) on the saved grid."""
    i, j = np.searchsorted(t, lo), np.searchsorted(t, hi)
    return float((ln_d[j] - ln_d[i]) / (t[j] - t[i]))


def fits(S):
    th = str(MAIN_THRESHOLD)
    F = {}
    k = np.array(S["step_sweep"]["k"])
    T = np.array(S["step_sweep"]["horizon"][th])
    m = np.isin(k, K_FIT) & np.isfinite(T)
    slope, icpt, se = linfit(k[m], T[m])
    F["step"] = {"k_used": k[m].tolist(), "slope": slope, "intercept": icpt, "se": se,
                 "lambda": 4 * LN2 / slope, "lambda_se": 4 * LN2 / slope ** 2 * se}
    # the same fit at the other thresholds, to measure the dependence on the threshold
    F["step_by_threshold"] = {}
    for other in S["step_sweep"]["horizon"]:
        To = np.array(S["step_sweep"]["horizon"][other])
        mo = np.isin(k, K_FIT) & np.isfinite(To)
        so, _, _ = linfit(k[mo], To[mo])
        F["step_by_threshold"][other] = 4 * LN2 / so

    F["precision_by_k"] = {}
    for kfix, d in S["precision_sweep"].items():
        p = np.array(d["p"])
        Tp = np.array(d["horizon"][th])
        mp = np.isfinite(Tp) & (Tp > T_WIN[0]) & (Tp <= T_WIN[1])
        sl, ic, sep = linfit(p[mp], Tp[mp])
        F["precision_by_k"][kfix] = {"p_used": p[mp].tolist(), "slope": sl, "intercept": ic,
                                     "se": sep, "lambda": LN2 / sl, "lambda_se": LN2 / sl ** 2 * sep}
    F["precision"] = F["precision_by_k"]["12"]

    F["best"] = {}
    for p, d in S["mixed"].items():
        Tm_ = np.array(d["horizon"], float)
        i = int(np.nanargmax(Tm_))
        F["best"][p] = {"k": d["k"][i], "T": float(Tm_[i])}
    S["fits"] = F


def main(reduce_only=False):
    import dp
    dt_save = 2.0 ** -dp.SAVE_K
    curves, summary = {}, {"units": "time in sqrt(l/g); distance in l",
                           "seconds_per_unit_for_1m": float(1 / np.sqrt(9.8))}

    # ---- (a) truncation only: step sweep at 237 bits ---------------------
    ref = load("h", runs.P_REF, runs.K_REF, runs.T_MAIN)
    t_main = np.arange(len(ref)) * dt_save
    curves["t_main"] = t_main
    ks = list(range(4, runs.K_REF))
    hz = {th: [] for th in THRESHOLDS}
    for k in ks:
        ld = log10_bob_distance(load("h", runs.P_REF, k, runs.T_MAIN), ref)
        curves[f"h_p237_k{k:02d}"] = ld
        for th in THRESHOLDS:
            hz[th].append(horizon(t_main, ld, th))
    summary["step_sweep"] = {"k": ks, "horizon": {str(th): hz[th] for th in THRESHOLDS}}

    # energy error for a few of them, to contrast with trajectory error
    for k in (6, 8, 10):
        curves[f"dE_p237_k{k:02d}"] = energy_error(load("h", runs.P_REF, k, runs.T_MAIN))
    curves["dE_p053_k10"] = energy_error(load("h", 53, 10, runs.T_MAIN))

    # ---- (b) roundoff only: precision sweep at fixed step -----------------
    summary["precision_sweep"] = {}
    for k in (8, 12, 16):
        refp = load("p", runs.P_REF, k, runs.T_PREC)
        t_prec = np.arange(len(refp)) * dt_save
        curves["t_prec"] = t_prec
        ps = [p for (kind, p, kk, _, _) in runs.jobs() if kind == "p" and kk == k and p != runs.P_REF]
        ps = sorted(set(ps))
        hz = {th: [] for th in THRESHOLDS}
        for p in ps:
            ld = log10_bob_distance(load("p", p, k, runs.T_PREC), refp)
            curves[f"p_p{p:03d}_k{k:02d}"] = ld
            for th in THRESHOLDS:
                hz[th].append(horizon(t_prec, ld, th))
        summary["precision_sweep"][str(k)] = {"p": ps, "horizon": {str(th): hz[th] for th in THRESHOLDS}}

    # ---- (c) both at once: step sweep at working precisions ---------------
    summary["mixed"] = {}
    for p in (24, 32, 40, 53, 64):
        kk = list(range(4, 18))
        hzp = []
        for k in kk:
            ld = log10_bob_distance(load("h", p, k, runs.T_MAIN), ref)
            curves[f"m_p{p:03d}_k{k:02d}"] = ld
            hzp.append(horizon(t_main, ld, MAIN_THRESHOLD))
        summary["mixed"][str(p)] = {"k": kk, "horizon": hzp}

    # ---- (d) direct measurement of the growth of a perturbation -----------
    base = load("h", runs.P_REF, 14, runs.T_MAIN)
    for which in (0, 3):
        curves[f"ly_c{which}"] = log10_state_distance(load("ly", runs.P_REF, 14, runs.T_MAIN, which), base)
    summary["direct"] = direct_rates(t_main, curves)

    # ---- how well the step-sweep curves collapse under h**-4 ----------------
    # Running maxima, as plotted, and steps fine enough for RK4 to be in its
    # asymptotic regime.
    raw = np.array([running_max(curves[f"h_p237_k{k:02d}"]) for k in range(8, 17)])
    stack = raw + 4 * np.log10(2.0) * np.arange(8, 17)[:, None]
    ok = (t_main > 2) & np.all(raw < -3, axis=0)
    summary["collapse"] = {"decades_spanned": float(stack[:, ok].max() - stack[:, ok].min()),
                           "max_spread_dex": float(np.max(np.ptp(stack[:, ok], axis=0))),
                           "median_spread_dex": float(np.median(np.ptp(stack[:, ok], axis=0))),
                           "t_max": float(t_main[ok].max())}
    # observed order of RK4 from the error at t = 10
    kk = np.arange(8, 17)
    sl, _, se = linfit(kk, [curves[f"h_p237_k{k:02d}"][160] / np.log10(2.0) for k in kk])
    summary["rk4_observed_order"] = {"order": -sl, "se": se}

    # energy error of the ordinary double-precision run used in the energy figure
    summary["energy"] = {"max_dE_p053_k10": float(np.max(curves["dE_p053_k10"])),
                         "horizon_p053_k10": summary["mixed"]["53"]["horizon"][summary["mixed"]["53"]["k"].index(10)],
                         "rod_p053_k10": horizon(t_main, curves["m_p053_k10"], 1.0)}

    # Uncertainty of the long-time exponent: the standard error of the mean of
    # finite-time exponents over consecutive 160-unit windows of the 2e4-unit
    # two-trajectory run, for the paper's initial condition.
    L = np.load(ROOT / "data" / "lyapunov.npz")
    S_cum = L["running"][:, 0] * L["t"]          # accumulated log growth
    w = int(round(160 / (L["t"][1] - L["t"][0])))
    blocks = (S_cum[w::w] - S_cum[:-w:w]) / 160.0
    summary["benettin_se"] = float(blocks.std(ddof=1) / np.sqrt(len(blocks)))
    summary["benettin_block_sd"] = float(blocks.std(ddof=1))

    # exponent gamma of the roundoff term: at fixed precision and fixed early
    # time, how the error changes between steps 2**-8 and 2**-16
    early = (t_prec > 5) & (t_prec < 40)
    g = []
    for p in (32, 36, 40, 48, 53, 64, 80, 96, 113, 128):
        a = running_max(curves[f"p_p{p:03d}_k08"])[early]
        b = running_max(curves[f"p_p{p:03d}_k16"])[early]
        g.append(float(np.median(b - a) / (8 * np.log10(2.0))))
    summary["gamma"] = {"median": float(np.median(g)), "min": min(g), "max": max(g)}

    fits(summary)
    np.savez_compressed(ROOT / "data" / "analysis.npz", **curves)
    (ROOT / "data" / "summary.json").write_text(json.dumps(summary, indent=1))
    if not reduce_only:
        write_numbers(summary)
    print(json.dumps(summary["fits"], indent=1))
    print(json.dumps(summary["direct"], indent=1))
    print(json.dumps(summary["collapse"], indent=1), summary["rk4_observed_order"], summary["energy"], summary["gamma"])


def write_numbers(S):
    """numbers.tex: every number quoted in the manuscript, as a macro."""
    F = S["fits"]
    sec = S["seconds_per_unit_for_1m"]
    L = np.load(ROOT / "data" / "lyapunov.npz")
    fin = L["final"]
    others = fin[1:]
    chaotic = others[others > 0.05]
    O = json.loads((ROOT / "data" / "orders.json").read_text())
    lam = float(fin[0])

    def T_of(kind, key, k):
        d = S[kind] if key is None else S[kind][key]
        return d["horizon"]["0.01"][d["k"].index(k)] if "0.01" in d["horizon"] else d["horizon"][d["k"].index(k)]

    CH = json.loads((ROOT / "data" / "checks.json").read_text())
    gfit = CH["gamma"]["gamma"]
    best = F["best"]
    rows = []
    names = {"24": "24 (single)", "32": "32", "40": "40", "53": "53 (double)", "64": "64 (extended)"}
    for p in ("24", "32", "40", "53", "64"):
        b = best[p]
        rows.append(f"{names[p]} & $2^{{-{b['k']}}}$ & {b['T']:.0f} & {b['T'] * sec:.0f} \\\\")
    Tdbl = best["53"]["T"]
    lamFT = F["step"]["lambda"]
    m = {
        "secPerUnit": f"{sec:.3f}",
        "lamBen": f"{lam:.3f}",
        "lamBenEns": f"{np.median(chaotic):.3f}",
        "nEns": f"{len(others)}",
        "nChaotic": f"{len(chaotic)}",
        "nReg": f"{len(others) - len(chaotic)}",
        "lamDir": f"{S['direct']['c0_0_160']['lambda']:.2f}",
        "lamDirEarly": f"{S['direct']['c0_0_80']['lambda']:.2f}",
        "lamDirLate": f"{S['direct']['c0_80_160']['lambda']:.2f}",
        "lamDirOther": f"{S['direct']['c3_0_160']['lambda']:.3f}",
        "slopeStep": f"{F['step']['slope']:.1f}",
        "slopeStepSE": f"{F['step']['se']:.1f}",
        "slopeStepPred": f"{4 * LN2 / lam:.1f}",
        "lamStep": f"{F['step']['lambda']:.2f}",
        "lamStepSE": f"{F['step']['lambda_se']:.2f}",
        "slopePrec": f"{F['precision']['slope']:.2f}",
        "slopePrecSE": f"{F['precision']['se']:.2f}",
        "slopePrecPred": f"{LN2 / lam:.2f}",
        "lamPrec": f"{F['precision']['lambda']:.2f}",
        "lamPrecSE": f"{F['precision']['lambda_se']:.2f}",
        "gammaRound": f"{S['gamma']['median']:.1f}",
        "gammaLo": f"{S['gamma']['min']:.1f}",
        "gammaHi": f"{S['gamma']['max']:.1f}",
        "lamDirWin": f"{S['direct']['c0_30_160']['lambda']:.2f}",
        "lamPrecCoarse": f"{F['precision_by_k']['8']['lambda']:.2f}",
        "lamPrecFine": f"{F['precision_by_k']['16']['lambda']:.2f}",
        "lamExcess": f"{100 * (F['step']['lambda'] / lam - 1):.0f}",
        "lamExcessLo": f"{min(100 * (x / lam - 1) for x in (F['step']['lambda'], F['precision']['lambda'], S['direct']['c0_30_160']['lambda'])):.0f}",
        "lamExcessHi": f"{max(100 * (x / lam - 1) for x in (F['step']['lambda'], F['precision']['lambda'], S['direct']['c0_30_160']['lambda'])):.0f}",
        "lamStepThrLo": f"{min(F['step_by_threshold'].values()):.2f}",
        "lamStepThrHi": f"{max(F['step_by_threshold'].values()):.2f}",
        "lamBenSE": f"{S['benettin_se']:.3f}",
        "TdoubleRod": f"{S['energy']['rod_p053_k10']:.0f}",
        "TsingleFine": f"{S['mixed']['24']['horizon'][S['mixed']['24']['k'].index(17)]:.0f}",
        "collapseSpan": f"{S['collapse']['decades_spanned']:.0f}",
        "collapse": f"{S['collapse']['max_spread_dex']:.2f}",
        "rkOrder": f"{S['rk4_observed_order']['order']:.4f}",
        "ordEuler": f"{O['euler']['observed_order']:.3f}",
        "ordMid": f"{O['midpoint']['observed_order']:.3f}",
        "TEulerFine": f"{O['euler']['horizon'][-1]:.0f}",
        "TRKcoarse": f"{T_of('step_sweep', None, 4):.0f}",
        "TkEight": f"{T_of('step_sweep', None, 8):.0f}",
        "TkEleven": f"{T_of('step_sweep', None, 11):.0f}",
        "TBestDouble": f"{Tdbl:.0f}",
        "TBestDoubleSec": f"{Tdbl * sec:.0f}",
        "kBestDouble": f"{best['53']['k']}",
        "TBestSingle": f"{best['24']['T']:.0f}",
        "TBestSingleSec": f"{best['24']['T'] * sec:.0f}",
        "kBestSingle": f"{best['24']['k']}",
        "kRatio": f"{2 ** (17 - best['53']['k'])}",
        "TdoubleFine": f"{S['mixed']['53']['horizon'][S['mixed']['53']['k'].index(17)]:.0f}",
        "TdoubleKten": f"{S['energy']['horizon_p053_k10']:.0f}",
        "dEexp": f"{int(np.floor(-np.log10(S['energy']['max_dE_p053_k10'])))}",
        "costFactor": f"{float(f'{np.exp(lam * Tdbl / 4):.3g}'):.0f}",
        "extraBits": f"{lam * Tdbl * (4 + gfit) / (4 * LN2):.0f}",
        "costTotal": f"{float(f'{2 * np.exp(lam * Tdbl / 4):.3g}'):.0f}",
        "costTotalFT": f"{float(f'{2 * np.exp(lamFT * Tdbl / 4):.2g}'):.0f}",
        "costFactorFT": f"{float(f'{np.exp(lamFT * Tdbl / 4):.2g}'):.0f}",
        "extraBitsFT": f"{F['step']['lambda'] * Tdbl * (4 + gfit) / (4 * LN2):.0f}",
        "decadeSIFT": f"{4 * np.log(10) / (F['step']['lambda'] / sec):.0f}",
        "lamSI": f"{lam / sec:.2f}",
        "decadeSI": f"{4 * np.log(10) / (lam / sec):.0f}",
        "bestRows": NL.join(rows),
    }
    m.update(window_numbers(S))
    m.update(check_numbers(S, CH))
    lines = ["% Generated by code/analysis.py from data/summary.json. Do not edit by hand."]
    for k, v in m.items():
        lines.append(BS + "newcommand{" + BS + k + "}{" + v + "}")
    (ROOT / "numbers.tex").write_text(NL.join(lines) + NL, encoding="utf-8")


def window_numbers(S):
    """Which interval each growth-rate estimate samples, the scatter of
    finite-time rates, and the checks of the ceiling and of the midpoint rule.
    Everything here is computed from stored data."""
    F = S["fits"]
    C = np.load(ROOT / "data" / "analysis.npz")
    t = C["t_main"]
    ln_d = C["ly_c0"] * np.log(10.0)
    k = np.array(S["step_sweep"]["k"])
    Tk = np.array(S["step_sweep"]["horizon"]["0.01"])
    ks = np.isin(k, K_FIT)
    d12 = S["precision_sweep"]["12"]
    Tp = np.array(d12["horizon"]["0.01"], float)
    pm = np.isfinite(Tp) & (Tp > T_WIN[0]) & (Tp <= T_WIN[1])
    lo_s, hi_s = float(Tk[ks].min()), float(Tk[ks].max())
    lo_p, hi_p = float(Tp[pm].min()), float(Tp[pm].max())

    # finite-time rates of the long two-trajectory run over windows of fixed length
    L = np.load(ROOT / "data" / "lyapunov.npz")
    S_cum = L["running"][:, 0] * L["t"]
    dtl = float(L["t"][1] - L["t"][0])
    net0 = net_rate(t, ln_d, 0, 160)

    def blocks(width):
        w = int(round(width / dtl))
        return (S_cum[w::w] - S_cum[:-w:w]) / width
    b160, b120 = blocks(160), blocks(120)

    # the same fits with each window ended where its own base orbit leaves the
    # true one: the precision sweep at h = 2**-12 (base: the 237-bit run at that
    # step) and the perturbed pair (base: the 237-bit run at h = 2**-14)
    T12 = float(Tk[list(k).index(12)])
    T14 = float(Tk[list(k).index(14)])
    pr = np.isfinite(Tp) & (Tp > T_WIN[0]) & (Tp <= T12)
    sl_r, _, se_r = linfit(np.array(d12["p"])[pr], Tp[pr])
    mr = (t > SLOW_START) & (t <= T14)
    dir_r, _, _ = linfit(t[mr], ln_d[mr])

    # step windows: the range of lambda over neighbouring choices of K_FIT
    lam_k = [F["step"]["lambda"]]
    for lo_k, hi_k in [(a, b) for a in range(5, 10) for b in range(14, 18)]:
        mm = (k >= lo_k) & (k <= hi_k)
        sl, _, _ = linfit(k[mm], Tk[mm])
        lam_k.append(4 * LN2 / sl)

    # the two halves of K_FIT, each with the net growth rate of the perturbation
    # between its first and last horizons
    half = {}
    for name, lo_k, hi_k in (("A", 7, 11), ("B", 12, 16)):
        mm = (k >= lo_k) & (k <= hi_k)
        sl, _, _ = linfit(k[mm], Tk[mm])
        half[name] = (4 * LN2 / sl, net_rate(t, ln_d, float(Tk[mm].min()), float(Tk[mm].max())))

    # the ceiling of table 2: slopes of T_max and of the best k against p
    ps = [24, 32, 40, 53, 64]
    g = json.loads((ROOT / "data" / "checks.json").read_text())["gamma"]["gamma"]
    tm_sl, _, tm_se = linfit(ps, [F["best"][str(p)]["T"] for p in ps])
    kb_sl, _, kb_se = linfit(ps, [F["best"][str(p)]["k"] for p in ps])

    # the same RK4 with the operations in another order (reorder_check.py)
    R = json.loads((ROOT / "data" / "reorder.json").read_text())
    re_sl, _, re_se = linfit(ps, [R[str(p)]["best_T"] for p in ps])

    O = json.loads((ROOT / "data" / "orders.json").read_text())
    mid = O["midpoint"]
    sh = json.loads((ROOT / "data" / "shadow_check.json").read_text())

    # the fall of the horizon from h = 2**-8 to 2**-16 at the shared precisions,
    # against the fall that the fitted gamma predicts (equation 7)
    P8, P16 = S["precision_sweep"]["8"], S["precision_sweep"]["16"]
    T8 = np.array(P8["horizon"]["0.01"], float)
    T16 = np.array(P16["horizon"]["0.01"], float)
    pp = np.array(P8["p"])
    sh_m = (pp >= 24) & (pp <= 80)
    shift = T8[sh_m] - T16[sh_m]
    shift_pred = g * 8 * LN2 / F["precision"]["lambda"]

    # precision windows: lambda from the horizons with p_min <= p <= p_max
    def prec_lam(key, a, b):
        d = S["precision_sweep"][key]
        q = np.array(d["p"], float)
        Tq = np.array(d["horizon"]["0.01"], float)
        mq = (q >= a) & (q <= b) & np.isfinite(Tq)
        return LN2 / linfit(q[mq], Tq[mq])[0]
    prec_win = {(key, a, b): prec_lam(key, a, b)
                for key in ("8", "12", "16") for a in (24, 28, 32) for b in (53, 64, 80, 96)}

    def block_se(r):
        r = np.array(r)
        tot = r * np.arange(1, len(r) + 1)
        b = np.diff(np.concatenate([[0.0], tot]))
        return float(b.std(ddof=1) / np.sqrt(len(b)))

    return {
        "netFull": f"{net0:.3f}",
        "netSlow": f"{net_rate(t, ln_d, 0, SLOW_START):.2f}",
        "netAfter": f"{net_rate(t, ln_d, SLOW_START, 160):.2f}",
        "slowStart": f"{SLOW_START:.0f}",
        "netStepWin": f"{net_rate(t, ln_d, lo_s, hi_s):.2f}",
        "netPrecWin": f"{net_rate(t, ln_d, lo_p, hi_p):.2f}",
        "TstepLo": f"{lo_s:.8g}", "TstepHi": f"{hi_s:.8g}",
        "TprecLo": f"{lo_p:.8g}", "TprecHi": f"{hi_p:.8g}",
        "fracTypical": f"{100 * np.mean(b160 >= net0):.0f}",
        "nBlocks": f"{len(b160)}",
        "sdOneTwenty": f"{b120.std(ddof=1):.2f}",
        "fracAbove": f"{100 * np.mean(b120 > F['step']['lambda']):.0f}",
        "lamPrecRestr": f"{LN2 / sl_r:.2f}", "lamPrecRestrSE": f"{LN2 / sl_r ** 2 * se_r:.2f}",
        "lamDirRestr": f"{dir_r:.2f}",
        "TbaseTwelve": f"{T12:.0f}", "TbaseFourteen": f"{T14:.0f}",
        "lamStepWinLo": f"{min(lam_k):.2f}", "lamStepWinHi": f"{max(lam_k):.2f}",
        "windowRows": NL.join(
            f"{a} & " + " & ".join(
                f"{4 * LN2 / linfit(k[(k >= a) & (k <= b)], Tk[(k >= a) & (k <= b)])[0]:.2f}"
                for b in range(13, 18)) + r" \\"
            for a in range(5, 11)),
        "shiftPred": f"{shift_pred:.1f}", "shiftMean": f"{shift.mean():.1f}",
        "shiftLo": f"{shift.min():.1f}", "shiftHi": f"{shift.max():.1f}",
        "shiftRuns": f"{int(sh_m.sum())}",
        "precWinLo": f"{min(prec_win.values()):.2f}", "precWinHi": f"{max(prec_win.values()):.2f}",
        "precWindowRows": NL.join(
            f"$2^{{-{key}}}$ & {a} & " + " & ".join(f"{prec_win[(key, a, b)]:.2f}" for b in (53, 64, 80, 96)) + r" \\"
            for key in ("8", "12", "16") for a in (24, 28, 32)),
        "lamStepHalfA": f"{half['A'][0]:.2f}", "lamStepHalfB": f"{half['B'][0]:.2f}",
        "netHalfA": f"{half['A'][1]:.2f}", "netHalfB": f"{half['B'][1]:.2f}",
        "reorderMaxDiff": f"{max(R[str(p)]['max_abs_diff'] for p in ps):.0f}",
        "reorderTmaxDiff": f"{max(abs(R[str(p)]['best_T'] - F['best'][str(p)]['T']) for p in ps):.0f}",
        "reorderTmaxSlope": f"{re_sl:.2f}", "reorderTmaxSlopeSE": f"{re_se:.2f}",
        "TmaxSlope": f"{tm_sl:.2f}", "TmaxSlopeSE": f"{tm_se:.2f}",
        "TmaxSlopePred": f"{LN2 / F['precision']['lambda'] * 4 / (4 + g):.2f}",
        "kBestSlope": f"{kb_sl:.2f}", "kBestSlopeSE": f"{kb_se:.2f}",
        "kBestSlopePred": f"{1 / (4 + g):.2f}",
        "kOptShift": f"{np.log2(4 / g) / (4 + g):.1f}",
        "slopeMid": f"{mid['slope']:.1f}", "slopeMidSE": f"{mid['se']:.1f}",
        "lamMid": f"{mid['lambda']:.2f}", "lamMidSE": f"{2 * LN2 / mid['slope'] ** 2 * mid['se']:.2f}",
        "collapseTmax": f"{S['collapse']['t_max']:.0f}",
        "keSingle": f"{sh['float32']['mean_KE']:.3f}", "keDouble": f"{sh['float64']['mean_KE']:.3f}",
        "keSingleSE": f"{block_se(sh['float32']['running']):.3f}",
        "keDoubleSE": f"{block_se(sh['float64']['running']):.3f}",
    }


def check_numbers(S, CH):
    """Numbers from checks.py, classroom.py and lyapunov_convergence.py."""
    def sci(x, digits=0):
        e = int(np.floor(np.log10(x)))
        return f"{x / 10 ** e:.{digits}f}" + BS + "times10^{" + str(e) + "}"

    R, N, GS, TR = CH["reference"], CH["nested_summary"], CH["growth_summary"], CH["truncation"]
    RS, GA, HS, TH, W = CH["rounding_summary"], CH["gamma"], CH["heldout_summary"], CH["thresholds"], CH["windows"]
    G = np.load(ROOT / "data" / "growth.npz")
    t, ln_s = G["t_long"], G["state_th1"] * np.log(10.0)
    L = np.load(ROOT / "data" / "lyapunov.npz")
    S_cum = L["running"][:, 0] * L["t"]
    w = int(round(160 / float(L["t"][1] - L["t"][0])))
    b160 = (S_cum[w::w] - S_cum[:-w:w]) / 160.0
    net0 = net_rate(t, ln_s, 0, 160)
    CL = json.loads((ROOT / "data" / "classroom.json").read_text())
    LC = json.loads((ROOT / "data" / "lyapunov_convergence.json").read_text())
    conv = [v for d in LC["lambda"].values() for v in d["40000"]]
    conv2 = [v for d in LC["lambda"].values() for v in d["20000"]]
    lam = float(np.load(ROOT / "data" / "lyapunov.npz")["final"][0])
    return {
        "refChange": f"{max(abs(v) for v in R['change_k17'].values()):.3f}",
        "refHorizon": f"{R['ref18_horizon']:.0f}",
        "refErrLate": sci(R["ref18_error_at_last"], 2),
        "refAgree": sci(10 ** R["gbs_agreement_log10_max_to_160"]),
        "fracSixteen": f"{100 * R['fraction_of_true_error']['16']['max_dev']:.1f}",
        "fracSeventeen": f"{100 * R['fraction_of_true_error']['17']['max_dev']:.1f}",
        "mixedChange": f"{R['mixed_max_change']:g}",
        "nestedLo": f"{N['median_lo']:.2f}", "nestedHi": f"{N['median_hi']:.2f}",
        "nestedMin": f"{N['min']:.2f}", "nestedMax": f"{N['max']:.2f}",
        "nestedCos": f"{N['crossing_cos']:.4f}",
        "crossLo": f"{N['crossing_lo']:.3f}", "crossHi": f"{N['crossing_hi']:.3f}",
        # The growth rate of table 2 is that of the perturbed pair on the true
        # orbit (checks.py), measured with the lower bob over 30 < t < 160.
        "lamDirWin": f"{GS['rate_bob_lo']:.2f}",
        "lamExcessLo": f"{min(100 * (x / lam - 1) for x in (S['fits']['step']['lambda'], S['fits']['precision']['lambda'], GS['rate_bob_lo'])):.0f}",
        "lamExcessHi": f"{max(100 * (x / lam - 1) for x in (S['fits']['step']['lambda'], S['fits']['precision']['lambda'], GS['rate_bob_lo'])):.0f}",
        "rateBob": f"{GS['rate_bob_lo']:.3f}", "rateState": f"{GS['rate_state_lo']:.3f}",
        "bobBelow": f"{-CH['growth']['th1']['bob_minus_state_median_dex']:.2f}",
        "bobDip": f"{-CH['growth']['th1']['bob_minus_state_min_dex']:.1f}",
        "antiCatch": f"{CH['growth']['th1']['bob_at_1'] - CH['growth']['anti']['bob_at_1']:.1f}",
        "oldPairDex": f"{CH['old_pair']['max_dex_before']:.2f}",
        "oldPairAfter": f"{CH['old_pair']['max_dex_after']:.1f}",
        "omitMax": f"{CH['step_heldout']['50']['max_abs']:.1f}",
        "omitRms": f"{CH['step_heldout']['50']['rms']:.2f}",
        "predMax": f"{TR['bob']['max_miss_k9_17']['0.01']:.1f}",
        "predRms": f"{TR['bob']['rms_miss_k9_17']['0.01']:.2f}",
        "predMaxOther": f"{max(TR['bob']['max_miss_k9_17'].values()):.1f}",
        "predMaxCoarse": f"{TR['bob']['max_miss_k7_17']['0.01']:.0f}",
        "predMaxState": f"{TR['state']['max_miss_k9_17']['0.01']:.0f}",
        "scatterBob": f"{TR['bob']['scatter_dex']:.2f}", "scatterState": f"{TR['state']['scatter_dex']:.2f}",
        "followMedian": f"{RS['follow_median_dex']:.3f}", "followMax": f"{RS['follow_max_dex']:.2f}",
        "ownMax": f"{RS['own_max']:.1f}", "ownRuns": f"{RS['n_runs']}",
        "leadMedian": f"{RS['lead_median']:.0f}", "leadMax": f"{RS['lead_max']:.0f}",
        "gammaFit": f"{GA['gamma']:.2f}", "gammaRuns": f"{GA['n']}", "gammaScatter": f"{GA['scatter_dex']:.2f}",
        "gammaFactor": f"{10 ** GA['scatter_dex']:.0f}",
        "gammaTwoLo": f"{GA['two_step_min']:.1f}".replace("-", "$-$"), "gammaTwoHi": f"{GA['two_step_max']:.1f}",
        "oneRuns": str(RS["one_n"]),
        "oneRmsLo": f"{RS['one_rms_lo']:.1f}", "oneRmsHi": f"{RS['one_rms_hi']:.1f}", "oneMax": f"{RS['one_max']:.0f}",
        "lamPrecLong": f"{TH['precision_k12_to_240']['lambda']:.2f}",
        "lamPrecLongSE": f"{TH['precision_k12_to_240']['se']:.2f}",
        "lamPrecThrLo": f"{TH['precision_lo']:.2f}", "lamPrecThrHi": f"{TH['precision_hi']:.2f}",
        "heldTmaxLo": f"{HS['Tmax_miss_min']:.1f}", "heldTmaxHi": f"{HS['Tmax_miss_max']:.0f}",
        "heldRmsLo": f"{HS['rms_lo']:.1f}", "heldRmsHi": f"{HS['rms_hi']:.1f}",
        "heldWithin": f"{HS['best_k_within_one']}",
        "heldGammaLo": f"{HS['gamma_lo']:.2f}", "heldGammaHi": f"{HS['gamma_hi']:.2f}",
        "quadDiff": f"{HS['sum_vs_quadrature_max']:.0f}",
        # Growth of a perturbation of the true orbit. These replace the values
        # that window_numbers takes from the RK4 pair at h = 2**-14. The net
        # rates over fixed stretches use the state norm, as the two-trajectory
        # method does, and those between horizons use the lower bob.
        "netFull": f"{net0:.3f}",
        "netSlow": f"{net_rate(t, ln_s, 0, SLOW_START):.2f}",
        "netAfter": f"{net_rate(t, ln_s, SLOW_START, 160):.2f}",
        "fracTypical": f"{100 * np.mean(b160 >= net0):.0f}",
        "netStepWin": f"{W['th1']['step']:.2f}",
        "netPrecWin": f"{W['precision_discrete_k12']:.2f}",
        "netHalfA": f"{W['th1']['halfA']:.2f}", "netHalfB": f"{W['th1']['halfB']:.2f}",
        "lamDirWin": f"{GS['rate_bob_lo']:.2f}",
        "lamConvLo": f"{min(conv):.3f}", "lamConvHi": f"{max(conv):.3f}",
        "lamConvHalfLo": f"{min(conv2):.3f}", "lamConvHalfHi": f"{max(conv2):.3f}",
        "lamHigh": f"{100 * (max(S['fits']['step_by_threshold'].values()) / lam - 1):.0f}",
        "classLam": f"{CL['double']['lambda']:.2f}",
        "classFlatLo": f"{min(CL['single']['horizon'][1:8]):.8g}",
        "classFlatHi": f"{max(CL['single']['horizon'][1:8]):.8g}",
        "classRoundT": f"{CL['single_rounded']['best_T']:.0f}",
        "classRoundK": f"{CL['single_rounded']['best_k']}",
        "classMismatch": f"{100 * CL['single_rounded']['numpy_mismatch_rate']:.0f}",
        "classNumpy": CL['single_rounded']['numpy'],
        "classSingleList": ", ".join(f"{v:.1f}" for v in CL['single']['horizon'][:8]),
        "classRoundList": ", ".join(f"{v:.1f}" for v in CL['single_rounded']['horizon'][:8]),
        "classLamFine": f"{CL['double']['lambda_k7_9']:.2f}",
        "heldMax": f"{max(v['max'] for v in CH['heldout'].values()):.0f}",
        "lamStepNine": f"{4 * LN2 / linfit(np.array(S['step_sweep']['k'])[5:13], np.array(S['step_sweep']['horizon']['0.01'], float)[5:13])[0]:.2f}",
        "classBestK": f"{CL['single']['best_k']}", "classBestT": f"{CL['single']['best_T']:.0f}",
        "classPredMiss": f"{max(abs(a - b) for a, b in zip(CL['growth']['predicted'][4:], CL['double']['horizon'][4:])):.1f}",
        "classPredCoarse": f"{CL['growth']['max_miss']:.0f}",
        "classEarlyMiss": f"{max(abs(e['predicted'] - e['measured']) for e in CL['early']):.1f}",
        "classMinutes": f"{CL['seconds'] / 60:.0f}",
        "regPower": f"{CL['regular']['power_of_t']:.2f}",
        "regErr": sci(CL["regular"]["error_at_end"]),
        "rkOrderSE": f"{S['rk4_observed_order']['se']:.4f}",
    }


def refit():
    """Redo the fits and numbers.tex from data/summary.json and data/analysis.npz,
    without the raw trajectories that main() reads."""
    S = json.loads((ROOT / "data" / "summary.json").read_text())
    C = np.load(ROOT / "data" / "analysis.npz")
    S["direct"] = direct_rates(C["t_main"], C)
    fits(S)
    (ROOT / "data" / "summary.json").write_text(json.dumps(S, indent=1))
    from checks import refit_model
    refit_model(S, C)
    write_numbers(S)
    print(json.dumps(S["fits"]["precision_by_k"], indent=1))


if __name__ == "__main__":
    import sys
    if "--refit" in sys.argv:
        refit()
    else:
        main(reduce_only="--reduce" in sys.argv)
