# How long is a simulated double pendulum right?

A student computational project on how the step size and the floating-point precision limit the
time for which a chaotic trajectory is accurate, and how the Lyapunov exponent sets that time.

Arjun Pemmasani and Luke Wang, Harvey Mudd College. This started as our Math 165 final project in
fall 2025.

## Manuscript

Target: European Journal of Physics, Paper (Mechanics).

- ejp/manuscript.tex and .pdf: the manuscript, 16 pages, 6 figures and 3 tables. TeXcount gives
  4216 words including headings and captions, not counting references.
- ejp/supplement.tex and .pdf: a supplementary note of 5 pages (sections S1 to S6) with the
  details of the checks that the manuscript cites.
- ejp/cover_letter.tex and .pdf: the cover letter.

## Results

Time is in units of sqrt(l/g), which is 0.319 s for rods 1 m long. The horizon T of a run is the
first time its lower bob is 0.01 rod lengths from a reference.

- Every error curve is one growth curve G(t) times an amplitude. G is the separation of 2 runs
  whose releases differ by 2^-170. With RK4 in 237-bit arithmetic the amplitude is A h^4 with one
  constant A, and it gives the horizons for h = 2^-9 to 2^-17 to within 0.2 time units (rms 0.07).
  G has to be measured with the same observable as the horizon. With the state norm the largest
  miss is 9.
- The reference holds. An extrapolated midpoint rule of order 32 in 320-bit arithmetic
  (`code/gbs.py`) leaves every horizon for h >= 2^-16 unchanged at 4 thresholds, and those for
  2^-17 change by at most 0.125. Differences of nested steps fall by 2^3.93 to 2^4.00 per halving
  near the horizons.
- A straight-line fit of horizon against log2 h gives lambda = 0.35 +/- 0.02, and against the
  number of bits 0.35 +/- 0.01. These are secants of ln G between the first and last fitted
  horizon. Moving either end of the window by 1 or 2 steps gives 0.33 to 0.39, half windows
  give 0.43 and 0.27, the 4 thresholds give 0.35 to 0.40 (steps) and 0.32
  to 0.35 (bits), and adding the 96-bit run gives 0.30 +/- 0.02. The long-time exponent from the
  two-trajectory method is 0.299, and it is converged in step, separation and averaging time to
  0.298 to 0.299 (`code/lyapunov_convergence.py`).
- The roundoff amplitude follows 2^-p h^-gamma with gamma = 0.50 fitted over 3 steps and 9
  precisions, but single runs scatter about the fit by 0.46 decades, a factor of 3. The error of a
  run read over 5 time units after it first reaches 1e-6 predicts that run's horizon to within 0.6
  time units, a median of 25 time units ahead.
- Held-out test. With A from the step sweep and the roundoff constants fitted with the target
  precision left out, the model predicts the best step at each of 5 precisions to within one
  halving, the longest horizon to within 0.1 to 9 time units, and all 14 steps with rms error 2.6
  to 5.9.
- In double precision no step keeps the pendulum accurate past about 100 time units (32 s for 1 m
  rods). The best step is 2^-11. In single precision the best is 53, at 2^-7.
- With 11-bit arithmetic and h = 2^-12 the pendulum never moves. The velocity falls by h per step
  for 2048 steps and reaches -1/2, where the next sum is a tie that rounds to even, so it freezes.
  The increment to the angle is then 2^-13, a quarter of the 2^-11 needed to change the angle
  (`code/lowprec_check.py`, `code/stall_grid.py`).
- The roundoff-limited horizons depend on the order of the arithmetic operations
  (`code/reorder_check.py`).
- Doubling the double-precision horizon at the long-time rate takes about 1900 times the steps per
  unit time, 3700 times in total, and 49 more bits.
- Energy is conserved to 4e-11 in a double-precision run whose trajectory is lost at t = 92.
- Kinetic-energy averages over 1e4 time units agree between single and double precision
  (1.357 +/- 0.004 and 1.358 +/- 0.003), although the trajectories part after about 50 time units.
- The short route for a class uses hardware floats only (`code/classroom.py`, about 15 minutes with both single-precision sweeps).
  It gives lambda = 0.31 from 6 double-precision horizons (0.41 from the finest 3), predicts those horizons from the
  measured growth to within 0.4 for h = 2^-8 and 2^-9 and to within 4 for coarser steps, and finds the best single-precision step at 2^-6
  with T = 48, against 53 at 2^-7 in the main runs. The 2 programs do the same operations in the
  same order. The cause is that NumPy's float32 sine and cosine are not correctly rounded (they
  differ from the correctly rounded value in 12% of calls on this orbit, NumPy 2.4.2). With the 2
  functions computed in double precision and then rounded, the float32 run equals the 24-bit
  MPFR run bit for bit for k = 4 to 8, and the horizons agree at all 14 steps.

## Prior work

A literature search on 19 September 2026 found the main results already in the research
literature for other systems, and the manuscript cites them:

- Li, Zeng and Chou (2001): a given precision has a best step and a longest reliable time.
- Kehlet and Logg (2017): an error estimate of the form used here, with accumulated roundoff
  proportional to h^-1/2. Our fitted exponent is 0.50, with a scatter of a factor of 3.
- Wang and Li (2014, arXiv): reliable time is linear in the number of digits with slope
  ln B / lambda, which is the ln2 / lambda per bit law.
- Mendes and Nepomuceno (2016): the Lyapunov exponent from the divergence of two computations that
  round differently.
- Hayes (2004) and Faux and Godolphin (2021), both in AJP: shadowing, and floating-point pitfalls
  for students.
- Calvao and Penna (2015) in EJP and Rafat, Wheatland and Bedding (2009) in AJP: numerical studies
  of the double pendulum.
- Wild (2019): an undergraduate thesis at James Madison University that varies the word size in
  double pendulum simulations.

What is ours is the classroom treatment: making the precision a program parameter so the two errors
can be separated and measured, the collapse onto a perturbed trajectory, the stall, and doing all
of it on the double pendulum.

Wild's thesis uses the same ingredients (RK4, MPFR, the IEEE significand widths 11, 24, 53, 64 and
113, and comparison with the 113-bit run at the same step) and saw 3 of the same things: wider
formats stay accurate longer, the 11-bit solution is constant at h = 1e-4 (put down to underflow
there; the cause is the rounding stall above), and replacing h = 1e-4 by 2^-13 keeps the 53- and
64-bit runs accurate longer. Its results are qualitative, judged by eye from the l2 norm of the
state, and it lists relating the divergence time to the Lyapunov exponent as future work. The
manuscript cites the thesis at each of these 3 points.

We have read the abstract of Calvao and Penna (Crossref record, 20 November 2026) but not the full
paper. The abstract says the paper reviews algorithms and techniques used to study the double
pendulum and presents new results. The manuscript says only that, and says nothing about an optimum
step in it. Read the full paper before the revised manuscript is sent.

## Changes from the original project

- Steps are powers of two, not powers of ten. No binary format represents 10^-4 exactly, so runs at
  different precisions were using slightly different steps.
- Natural units (g = l = 1) remove every parameter, so no constant is rounded differently at each
  precision. The original used g = 9.8.
- Precisions follow the IEEE significand widths (24, 53, 64, 113, 237). The original list
  (11, 23, 52, 113, 237) mixed significand and fraction widths.
- In the precision sweep each run is compared with the 237-bit run at the *same* step, so the
  truncation error cancels exactly and only roundoff is left.
- Python with gmpy2 instead of Julia's BigFloat. Both wrap MPFR. The initial condition, the
  integrator and the 237-bit reference are unchanged.

## Reproducing everything

Needs Python 3 with numpy, matplotlib and gmpy2 (imageio-ffmpeg is optional, for MP4 output), and a
TeX distribution with lmodern, natbib, amsmath, graphicx, booktabs, setspace and hyperref. The
results here were made with Python 3.14.3, gmpy2 2.3.1 (MPFR 4.2.2, GMP 6.3.0), numpy 2.4.2 and
matplotlib 3.10.8 on Windows, where the interpreter is `py -3`.

```
cd code
python runs.py 20          # all simulations, about 35 minutes on 20 cores, 53 MB in data/raw
python lyapunov.py         # two-trajectory exponent, about 10 minutes
python orders.py 16        # Euler and midpoint check
python shadow_check.py     # long-time averages in single and double precision
python lowprec_check.py    # the 11-bit stall, step by step
python stall_grid.py       # the stall rule on a grid of precisions and steps
python reorder_check.py 16 # the same RK4 with the operations in a different order, about 15 minutes
python extra_runs.py 12    # midpoint-extrapolation reference and perturbed pairs, about 10 minutes
python checks.py           # reference, growth, amplitude and held-out checks -> data/checks.json
python lyapunov_convergence.py  # exponent against step, separation and time
python classroom.py --full # the hardware-only route for a class, about 15 minutes
python analysis.py --refit # error curves, horizons, fits -> data/*.json, numbers.tex
python figures.py          # figures/*.pdf and *.png
python animate.py both     # animations/*.gif and *.mp4
```

The raw trajectories in data/raw/ are not committed; runs.py regenerates them. The processed data,
figures and animations are committed. The snapshot figure needs the raw trajectories.

Build the manuscript from ejp/:

```sh
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
pdflatex supplement.tex     # after bibtex supplement, as for the manuscript
pdflatex cover_letter.tex
texcount -inc -sum manuscript.tex
```

Most numbers in the paper are macros in numbers.tex, generated by analysis.py.

## Layout

- ejp/: manuscript, supplementary note and cover letter
- figures/: figures in PDF and PNG
- animations/: step-size and precision animations in GIF and MP4
- code/: integrator, simulation drivers, analysis and plotting
- data/: processed curves, horizons, fitted slopes and check results
- refs.bib: bibliography
- numbers.tex: generated numerical macros
