# How long is a simulated double pendulum right?

Studying how long a double pendulum simulated by RK4 follows a reference.
We vary the step and precision separately, then predict a run we left out of the fit.

Arjun Pemmasani and Luke Wang, Harvey Mudd College. This started as our Math 165 final project in
fall 2025.

## Manuscript

- `ejp/manuscript.pdf` and its TeX source. The paper has 16 pages, 6 figures and 3 tables.
  TeXcount gives 4080 words including headings and captions.
- `ejp/supplement.pdf` and its TeX source. Sections S1 to S6 give the checks and classroom exercise.
- `ejp/cover_letter.pdf` and its TeX source.

## Results

Time is in units of sqrt(l/g), which is 0.319 s for rods 1 m long. The horizon T of a run is the
first time its lower bob is 0.01 rod lengths from a reference.

- For the step sweep, G is the separation of the lower bobs after we perturb the release by 2^-170.
  We fit A in A h^4 G over 30 < t < 50, leaving the step we want to predict out of the fit.
  At 237 bits the 9 horizons for k = 9 to 17 range from 85 to 148, where h = 2^-k.
  The largest miss is 0.1875 time units (rms 0.072). Ending the fit at 40 or 60 gives the same
  largest miss. The predictions use G over the whole run. See `step_heldout` in `data/checks.json`.
- Changing the reference to an extrapolated midpoint rule of order 32 at 320 bits leaves all
  14 horizons and all 70 working-precision horizons unchanged at the main tolerance.
  At the crossings the orders from triples of nested steps are 3.942 to 4.038 for k = 10 to 16.
- Straight-line fits to the step and precision sweeps give growth rates 0.35 +/- 0.02 and
  0.35 +/- 0.01. The 2 halves of the step window give 0.43 and 0.27. The net rate between
  its endpoints is 0.33. The long-time estimate from 2 trajectories is 0.299.
- For the precision sweep we measure G on the discrete orbit of each step. We estimate
  the amplitude over 5 time units starting at the later of t = 30 and the first crossing
  of 1e-6. One of 32 observed horizons after 30 came too soon for this test. For the
  other 31 the largest error was 0.5625 time units with a median lead of 19.8125 from
  the end of the interval. Four more runs had yet to cross by t = 240.
- The fitted roundoff law is B 2^-p h^-gamma with gamma = 0.50. The residual standard
  deviation is 0.46 decades. Leaving out each of 5 working precisions in turn, the sum
  of the amplitudes predicts the best sampled step to within one halving at all 5.
  Adding in quadrature gives 4 out of 5.
- The best of the 14 double-precision steps is 2^-11, with a horizon of about 101.
  At 24 bits the best is 2^-7 with a horizon of 53.
- At 11 bits and h = 2^-12 the angles stay fixed. After 2048 steps the first velocity
  reaches -1/2 and the next update rounds back to -1/2. The proposed angle increment
  is then -2^-13, a quarter of the distance to the rounding midpoint.
- Changing the order of the arithmetic changes some horizons by up to 10 time units
  over k = 4 to 16 (`code/reorder_check.py`).
- Doubling the double-precision horizon at the long-time rate takes about 1900 times the steps per
  unit time, 3700 times in total, and 49 more bits.
- In double precision at h = 2^-10 the absolute energy error stays below 1e-10 even after the trajectory is lost at t = 92.
- Kinetic-energy averages over 1e4 time units agree between single and double precision
  (1.357 +/- 0.004 and 1.358 +/- 0.003), although the trajectories part after about 50 time units.
- In the classroom exercise fit A only at k = 8. Before trying 7 or 9, predict both.
  At 7 we predict 67.25 and measure 71.25. At 9 we predict 85.25 and measure 84.875.
- The single-precision optimum moves from k = 6 to 7 if we evaluate sine and cosine
  in double precision and then round. The 2 evaluations differ on 12% of a sample of
  15366 values from the saved angles. The second implementation agrees with 24-bit
  MPFR at all recorded times for all 14 steps (`code/single_check.py`).

## Using the reduced data

From `code/`, run `python classroom.py --predict` to predict the horizons at 7 and 9
without doing either run. Use `python analysis.py --refit` to repeat the model tests and regenerate
`numbers.tex`. The inputs include the saved curves and reference checks. No raw trajectories
are needed. To inspect the classroom plots run `python classroom.py --replot`.
To do the whole exercise run `python classroom.py --full` (about 15 minutes).
The classroom script needs only NumPy and Matplotlib.

## Prior work

A literature search on 19 September 2026 found the main results already in the research
literature for other systems, and the manuscript cites these:

- Li, Zeng and Chou (2000, 2001) find a best step and a longest reliable time at each precision.
- Kehlet and Logg (2017): an error estimate of the form used here, with accumulated roundoff
  proportional to h^-1/2. Our fitted exponent is 0.50, with a scatter of a factor of 3.
- Wang and Li (2014, arXiv): reliable time is linear in the number of digits with slope
  ln B / lambda, which is the ln2 / lambda per bit law.
- Mendes and Nepomuceno (2016): the Lyapunov exponent from the divergence of two computations that
  round differently.
- Calvao and Penna (2015) in EJP: a review of numerical methods for the double pendulum. Its
  section 3 notes that RK4 has a best step near 10^-4 in double precision and that a smaller
  step loses accuracy. It gives no relation between the step, the precision and the time for
  which a run stays accurate.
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
manuscript cites the thesis for the first 2.

## Changes from the original project

- Steps are powers of two, not powers of ten. No binary format represents 10^-4 exactly, so runs at
  different precisions were using slightly different steps.
- Natural units (g = l = 1) remove every parameter, so no constant is rounded differently at each
  precision. The original used g = 9.8.
- Precisions follow the IEEE significand widths (24, 53, 64, 113, 237). The original list
  (11, 23, 52, 113, 237) mixed significand and fraction widths.
- In the precision sweep each run is compared with the 237-bit run at the *same* step, so both
  runs apply the same discrete map and only roundoff separates them.
- Python with gmpy2 instead of Julia's BigFloat. Both wrap MPFR. The initial condition, the
  integrator and the 237-bit reference are unchanged.

## Reproducing everything

Needs Python 3 with numpy, matplotlib and gmpy2 (imageio-ffmpeg is optional, for MP4 output), and a
TeX distribution with lmodern, natbib, amsmath, graphicx, booktabs, array, lineno, setspace and hyperref. The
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
python analysis.py --reduce # trajectories -> analysis.npz and summary.json
python reorder_check.py 16 # change the order of arithmetic, about 15 minutes
python extra_runs.py 12    # midpoint-extrapolation reference and perturbed pairs, about 10 minutes
python checks.py           # reference, growth, amplitude and held-out checks -> data/checks.json
python lyapunov_convergence.py  # exponent against step, separation and time
python classroom.py --full # the hardware-only route for a class, about 15 minutes
python single_check.py     # float32 against 24-bit MPFR at saved times, about 15 minutes
python analysis.py --refit # fit the reduced curves and generate numbers.tex
python figures.py          # figures/*.pdf and *.png
python animate.py both     # animations/*.gif and *.mp4
```

The raw trajectories are regenerated by `runs.py` and `extra_runs.py`. Figure 1 needs
the raw trajectories. The other figures can be drawn from the reduced data.

To build the manuscript, run the following from `ejp/`.

```sh
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
pdflatex supplement.tex
bibtex supplement
pdflatex supplement.tex
pdflatex supplement.tex
pdflatex cover_letter.tex
texcount -inc -brief manuscript.tex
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
