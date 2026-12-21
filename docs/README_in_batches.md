# QFP simulation grid: data format, reader and viewer

This README comes with every batch file of the QFP simulation grid: 32 768 simulations of impulsively generated fast
sausage wave trains guided by a field-aligned plasma slab in the solar corona, over the four free parameters of the
model. It describes what a batch holds, how to read and view the runs, the data format, the model and the numerics, and
their accuracy. The code that ran the grid is at https://github.com/Warwick-Solar/qfp-simulation-grid. The model is that
of Kolotkov, Luxton & Shepherd, *Dispersive widening of fast magnetoacoustic wave trains in the solar corona* (MNRAS).

## Quick start

Install the packages once, `pip install numpy h5py hdf5plugin matplotlib` (hdf5plugin decompresses the fields;
matplotlib is needed only by the example). Then, in the folder that holds the scripts:

```bash
python example_read_batch.py                  # run N of a batch: its summary, a frame of v_x, v_x against time
python qfp_grid_view.py <batch file or folder of batches>    # the viewer, in the browser (Ctrl+C stops it)
```

The scripts read the runs straight from the batch files, without unpacking them. To use them with downloaded batch
files, take them out of any one batch into the folder that holds the batches, e.g.
`tar -xf qfp_grid_batch003_runs00768-01023.tar example_read_batch.py qfp_grid_read.py qfp_grid_view.py
qfp_grid_view.html README.md`.

| file | what it does |
|---|---|
| `qfp_grid_read.py` | reader: loads a run from a batch file (without unpacking it), an unpacked batch, a folder of batches or a run file; computes the derived fields (ρ′, the total density ρ0 + ρ′ for pictures, B_x/B0, B_z/B0) from ξ_x; extends fields to x < 0 by symmetry |
| `example_read_batch.py` | example: loads run number N of BATCH (a batch file, an unpacked batch or a folder of batches; N from 0 to 255 in a batch, otherwise the run's number in the whole grid), prints its summary and plots v_x at frame FRAME and against time at a point |
| `qfp_grid_view.py`, `qfp_grid_view.html` | viewer: a small web server on your own computer that reads the runs and shows them in the browser |
| `README.md` | this file |

## The grid and its batches

The runs are the points of a scrambled Sobol sequence in the four parameters (`scipy.stats.qmc.Sobol`, seed 20261216),
uniform in the logarithm of each parameter over ρi/ρe 2–40, p 1–10, w_x 0.5–2 w and w_z 0.5–4 w, and rounded to three
significant figures (no parameter set repeats). A Sobol sequence was preferred to a Latin hypercube and to random draws:
- with a power of 2 runs, each parameter's range, cut into that many equal intervals, holds exactly one run (the
  property of a Latin hypercube); from 64 runs on, the four-dimensional coverage is as even as that of an optimised Latin
  hypercube and much more even than random draws (centred discrepancy at 64 runs, median of 20 seeds: Sobol 0.0010,
  optimised Latin hypercube 0.0010, plain Latin hypercube 0.0034, random 0.017);
- it is a sequence: with the same seed, the design of 2n runs starts with the design of n runs, so the grid can be
  extended by doubling the number of runs, keeping the existing ones. A held-out test set for machine learning can be
  drawn with another seed.

The grid is stored as 128 batch files of 256 consecutive runs, `qfp_grid_batch<b>_runs<first>-<last>.tar` (1.47–1.49 GB
each, 189 GB in all), with `index.json` (all runs, with their parameters, grid number, batch file and size, and the
design) and `batches/batches.json` (every batch with its runs, size and SHA-256 checksum). Since 256 is a power of 2,
each batch is itself a stratified sample of the whole parameter space (each parameter's range, cut into 256 equal
intervals, holds one of its runs before rounding), and batches 0 to k − 1 together form the design of 256k runs.

A batch file is an uncompressed tar file holding `runs/<name>.h5` (one file per run, named
`rho<ρi/ρe>_p<p>_wx<w_x>_wz<w_z>.h5`), its index `index_batch<b>.json`, the scripts and this README. The runs are already
compressed, so the tar adds nothing to their size, and each run lies in it as one block of bytes: the scripts read runs
in place, and `tar -xf` (or a double-click on a Mac) unpacks a batch into plain run files. Runs are numbered in the whole
grid as in the batch file names (`runs00256-00511`: runs 256 to 511) and within their batch from 0 to 255; each run file
records both (attributes `grid_number`, `batch_number`, `number_in_batch`), as does each entry of the batch index
(`grid_number`). Run files take 0.78–15.9 MB (median 5.5 MB).

## Reading in Python

```python
import qfp_grid_read as qr
run = qr.load('qfp_grid_batch000_runs00000-00255.tar', 2, verbose=True)   # run 2 of this batch, with a summary
# or: run = qr.load('folder_of_batches', 300)        # run 300 of the grid, from whichever batch holds it
# or: run = qr.load('runs/rho14_p2.29_wx1.15_wz0.621.h5')                  # an unpacked run file
i = int(abs(run['t'] - 40).argmin())
rho40 = qr.field(run, 'rho_prime', i)                  # rho'/rho_e at t = 40, shape (n_x, n_z), float32
full = qr.mirror_sausage(rho40, 'rho_prime')           # adds x < 0 (sausage symmetry); coordinates run['x_full']
vx = qr.field(run, 'vx')                               # all frames, (n_t, n_x, n_z)
j, k = int(abs(run['x'] - 0.4).argmin()), int(abs(run['z'] - 40).argmin())
series = vx[:, j, k]                                   # v_x(t) at x = 0.4 w, z - z0 = 40 w
rho_s = qr.series(run, 'rho_prime', j, k)              # a derived field at one point, all frames
```

`qr.load(..., verbose=True)` (or `print(qr.describe(run))`) prints a short summary of the run: its numbers, parameters,
grid (extent and spacing in x, z and t), array sizes, fields and units; `qr.describe(run, full=True)` adds the solver grid
and the storage. `qr.dataset_runs(folder)` lists every run found in a folder with its parameters; the viewer's sliders
find the run nearest to chosen parameters. A chunk holds all frames, so each call decompresses the whole field (about a
second for the largest runs): read all the frames you need in one call rather than frame by frame. With h5py alone:
`import hdf5plugin` before opening the file, then `f['window/vx_n'][:] * f['window/vx_absmax'][:][:, None, None]` (and
the inner and outer parts in runs refined in x, below). Grid steps differ between runs (`dx`, `dz`, `dt_window`): always
read the coordinates from the file.

## Data format

Each HDF5 file holds one run, for the half x ≥ 0 and the wave train travelling towards +z, with z measured from the
centre of the pulse z0 (the solution is odd in x, and the two trains are identical). It stores two fields, v_x and ξ_x,
each frame divided by its maximum and compressed with SZ3 (error bounds 3 × 10⁻³ for v_x and 10⁻⁴ for ξ_x, relative to
each frame's maximum). Everything else is derived from ξ_x.

| path | shape | content |
|---|---|---|
| attributes of `/` | | grid_number, batch_number, number_in_batch, rho_ratio, p, w_x, w_z, C_Ae, dx, dz, dt, courant, order, refinement_x, refinement_z, Lx, Lz, t_end, dt_window, window_cadence_aliasing, file_format, compression, sz3_bound_vx, sz3_bound_xi_x, derived_quantities, units, equations, initial and boundary conditions, symmetry notes, solver version, creation date, run time |
| `window/vx_n`, `window/xi_x_n` | (n_t, n_x, n_z) | v_x and ξ_x divided by `vx_absmax`, `xi_x_absmax` in each frame, for 0 ≤ x ≤ 30 w (every grid point) and 0 ≤ z − z0 ≤ L_z (every second grid point), every dt_window |
| or, in runs refined in x: `window/vx_n_inner`, `window/vx_n_outer` (and the same for xi_x) | (n_t, i_split + 1, n_z), (n_t, n_outer, n_z) | the same, split at x[i_split] ≈ 2 w (group attributes `i_split`, `outer_stride`): every x point up to x[i_split], then every `outer_stride`-th point (spacing 0.2 w) to x = 30 w; the reader restores the full grid by cubic interpolation |
| `window/x`, `window/z`, `window/t` | | coordinates of the full grid (z means z − z0) |
| `window/rho0` | (n_x,) | equilibrium density ρ0(x)/ρe |
| `window/<field>_absmax` | (n_t,) | maximum of \|field\| in the window at each frame, for vx, xi_x, rho_prime, rho_prime_rel, bx, bz, from the full-precision solution on the full grid; also the scale factors of vx and xi_x |

Derived fields (`qfp_grid_read.py` and the viewer use the same formulas): ρ′/ρe = −∂(ρ0 ξ_x)/∂x with ρ0 in units of ρe
(`rho_prime`); for pictures, the total density ρ/ρe = ρ0 + aρ′ (`rho_total`), where ρ′ is scaled in each frame (a) so
that its largest value on the axis is 10 per cent of ρ0 (`TOTAL_AXIS_AMPLITUDE` in `qfp_grid_read.py`), since the runs
are linear and their amplitude is arbitrary; B_x/B0 = ∂ξ_x/∂z (`bx`), B_z/B0 = −∂ξ_x/∂x (`bz`). Derivatives: fourth-order
centred differences on the stored grid, ghost points from the symmetries (ξ_x odd in x, even in z) and fourth-order
one-sided differences at the last two points in x and z. Symmetry in x: v_x, ξ_x and B_x are odd; ρ′/ρe, the total
density and B_z are even.

**Accuracy of the stored fields.** Tested on eight runs spread over the parameter space against the same fields with a
relative precision of 10⁻⁴ (12-bit mantissas), the worst per-frame errors for t ≥ 20, relative to each frame's maximum, are: v_x 0.1 % rms and 0.5 % at the
worst point; ρ′/ρ0 0.02 % and 1 %; B_x 0.02 % and 0.2 %; B_z 0.06 % and 2 % (the largest values in the steepest run,
ρi/ρe = 4.9, p = 9.2). The wavelet power of ρ′/ρ0 on the axis changes by at most 0.3 % of its maximum, that of v_x at
x = 5 w by at most 3 % (the weak field outside the slab, where the v_x bound sets the error). Peaks narrower than the
stored z spacing can fall between stored points, so the `*_absmax` values can exceed the maximum of a stored or derived
frame by a few per cent.

**Frame interval.** Frames are stored every 0.5 w/C_Ai, or 0.25 w/C_Ai in runs on a refined grid. Each run records in
`window_cadence_aliasing` the share of the variance of v_x at x = 0.4 w and of ρ′ at x = 0 (sampled every 0.04 w/C_Ai
during the run at z − z0 = 20, 45 and 70 w) that lies above the Nyquist frequency of the frames. Over the grid its median
is 1.4 × 10⁻⁶; it exceeds 10⁻³ in 1359 runs (4.1 per cent) and
reaches 1.0 × 10⁻² at most (run 22094); the largest values occur in runs with a high density contrast and w_z between
w and 1.15 w. In run 22094 the wavelet power computed from the frames differs from that of the
finely sampled series by 2.7–5.7 per cent of its maximum, and the peak moves by at most one step of the period grid
(about 4 per cent in period); the frames themselves are unaffected.

The crest analysis of Kolotkov, Luxton & Shepherd used x = 0.4 w (described there as x = 0.5 w, the nearest grid point);
x = 0.4 w is a grid point of every grid (dx = 0.2/n).

## Viewer

`python qfp_grid_view.py <batch file, dataset folder or folder of run files>` starts a small web server on this computer
(127.0.0.1 only; nothing leaves the computer) and opens the viewer in the browser; Ctrl+C in the terminal stops it.
Python reads the runs (with h5py and hdf5plugin: the browser cannot decompress SZ3) straight from the batch files and
sends the frames to the page. Choose the run with four **sliders**, one per parameter (log scales over the design
ranges; marks under each slider show the runs' values): releasing a slider opens the run nearest to the chosen value,
with the other three parameters as close as possible to the current run (log distance, scaled by each range, the moved
parameter weighted 16 times). **Runs to choose from**: all batches or one of them. Then choose the **field**: v_x, ξ_x
(stored), or, computed from ξ_x by `qfp_grid_read.py` (identical to reading them in Python), ρ′/ρe, the **total
density** ρ/ρe = ρ0 + ρ′, B_x/B0 and B_z/B0. For the total density ρ′ is scaled in each frame to make its largest value
on the axis 10 % of ρ0 (`rho_total` of `qfp_grid_read.py`); it is drawn in turbo colours on a scale fixed for each run:
ρi(1 − 0.12) to ρi(1 + 0.12) linearly on the top nine tenths of the colours, lower densities on the bottom tenth. The
unperturbed slab is therefore always the same colour (the middle of the upper part), and the wave train inside it stands
out (the colour scale and saturation settings below do not apply to it). In the steepest high-contrast runs ρ0 + ρ′ at
this amplitude can fall below ρe just outside the slab boundary, where the linear perturbation of a steep step is least
accurate. Opening a run decompresses it once (about a second for the largest runs; the two most recent runs stay in
memory). Then play or scrub t = 0–90. The map is mirrored to −x with the symmetry of each field. Colour scale of the
other fields: RdBu_r saturated at ±0.3 of the maximum in the displayed region (as in Fig. 2 of Kolotkov, Luxton &
Shepherd), or fixed to the maximum over the whole run to see the amplitude decay. z range: from z0 to the front of the
train (C_Ae t), the full stored range, or custom (22–60 reproduces the range of that figure).

**Time series and wavelet power at a point.** Click on the map, or type x and z − z0 and press Show. The viewer reads the
chosen field at the nearest stored point for all frames (derived fields with the same differences, at that point; for
the total density its relative perturbation ρ′/ρ0) and shows the series (normalised to its maximum; dots = the stored
frames, line = windowed-sinc (Lanczos, a = 6) interpolation between them, which follows the same series sampled every
0.04 to 0.3 % rms in a test at ρi/ρe = 4, p = 5.5, z − z0 = 40 w, where straight lines between the frames differ by
2.9 % rms and cut the peaks by up to 13 %) and its Morlet wavelet power (ω0 = 6, the algorithm of Torrence & Compo 1998:
zero padding to a power of 2, power |W|²Δt, normalised to its maximum; checked against their Python code to 5 × 10⁻¹⁵).
Periods run from twice the frame interval (the Nyquist period) to 32 w/C_Ai. The spectrum is drawn as in Kolotkov et al.
(2021, MNRAS 505, 3505, Fig. 2): the same colour table, power normalised to its maximum (colour bar 0.0–1.0 on the
right), a thin black contour at 1 % of the maximum, the region outside the cone of influence cross-hatched, period on a
log axis increasing downwards, boxed axes with inward ticks. A blue line marks the current time in both panels. The
point stays when the run or the field changes. The wavelet power is computed from the stored frames themselves.

Keys: space = play/pause, ← → = step. The server keeps the two most recent runs in memory (up to ~2 GB each for the
largest runs, float32) and sends each frame once; the page keeps up to ~400 MB of frames.

## Model

- Linear 2D wave equation for the transverse velocity, (1/C_A²(x)) ∂²v_x/∂t² = ∂²v_x/∂x² + ∂²v_x/∂z², zero β,
  uniform field along z, ρ0(x) = (ρi − ρe) sech²[(x/w)^p] + ρe.
- Units: lengths in w (the slab half-width), speeds in the internal Alfvén speed C_Ai, times in w/C_Ai, densities in ρe;
  the amplitude is arbitrary (linear problem).
- Pulse: v_x = (x/w_x) exp(−x²/w_x² − (z − z0)²/w_z²), ∂v_x/∂t = 0 (sausage symmetry). It launches two identical
  trains travelling towards +z and −z; the files hold the +z train.
- Displacement ξ_x = ∫v_x dt, accumulated during the run (trapezoidal rule at every step). With zero β and v_z = 0 the
  density and magnetic field perturbations follow from it (Kupriyanova et al. 2022, *Radiophysics and Quantum
  Electronics* 65, 263, eqs. 3–5): ρ′ = −∂(ρ0 ξ_x)/∂x, B_x/B0 = ∂ξ_x/∂z, B_z/B0 = −∂ξ_x/∂x.

## Numerics

The solver keeps the scheme of Kolotkov, Luxton & Shepherd (hereafter the paper) where it can: leapfrog time stepping with the same first
step, dt = 0.02 where the Courant condition allows, their grid (dx = 0.2 w, dz = 400/2200 ≈ 0.18 w) as the base grid, and
v_x = 0 on the outer boundaries. It differs in the following.
1. **Quarter domain.** The solution is odd in x and even in z − z0, so only x ≥ 0, z ≥ z0 is computed (v_x = 0 at
   x = 0, ∂v_x/∂z = 0 at z = z0).
2. **Domain and time step scale with C_Ae = (ρi/ρe)^½.** L_x = (C_Ae t_end + x_win)/2 + 3w_x + 5 and
   L_z = C_Ae t_end + 3w_z + 5 (t_end = 90, x_win = 30), so no wave reflected from x = L_x or z = L_z enters the stored
   window before t_end; dt = 0.02 halved until the Courant number C_Ae dt (1/dx² + 1/dz²)^½ ≤ 0.5 (on a refined grid
   dt starts from 0.02/max(n_x, n_z), so that the frame interval stays a multiple of dt).
3. **Active region.** Each step updates only the part of the domain the waves can have reached (pulse extent + C_Ae t
   + 10 w); the result is identical to a full update to ~10⁻¹⁴.
4. **Fourth-order differences in x and z** (stencil (−1, 16, −30, 16, −1)/12h², two ghost layers carrying the symmetry
   and boundary conditions), instead of second order.
5. **Grid rule.** The base grid is divided by 2, 4, … in x where min(w_x, 7/p) < 1 and in z where w_z < 1, i.e.
   dx ≤ 0.2 w_x, dz ≤ 0.18 w_z, and dx ≤ 0.2·7/p for profiles steeper than p = 7 (dx = 0.1 w for 7 < p ≤ 10): at
   p = 10 the transition at x = w is only ~0.2 w wide, and on the 0.2 w grid the train's phase drifts by up to ~0.5 rad
   by z − z0 = 70 w.
6. **Output sampling follows the grid.** The window keeps every x grid point and every second z grid point, and is
   saved every 0.5/max(n_x, n_z) w/C_Ai.
7. **Compiled time step.** With Numba installed, each time step is one compiled pass over the grid, doing the same
   arithmetic in the same order as the NumPy path: the stored files are bitwise identical either way.
8. **Stored fields: v_x and ξ_x.** ρ′, B_x/B0 and B_z/B0 follow from ξ_x by spatial derivatives and are not stored.
   v_x is stored as well, because recovering it from ξ_x by time differences of the frames would be ~4 % wrong (rms) at
   the frame interval, whatever the stencil order: the error comes from components with periods near the Nyquist period
   of the frames.
9. **Per-frame normalisation and SZ3 compression.** Each frame of v_x and ξ_x is divided by its maximum and compressed
   with SZ3, an error-bounded lossy compressor (HDF5 filter from `hdf5plugin`), from the full-precision solution at the
   end of each run. In runs refined in x, the window beyond x ≈ 2 w is stored at the base spacing 0.2 w, so that no part
   of any run is stored more coarsely than the base grid. Chunks hold all frames and 512 points in z. In the eight test
   runs this made the files 24 times smaller than the same fields rounded to 12-bit mantissas and compressed losslessly
   (unrefined runs 9.6 times, refined in z 23 times, refined in x 27 times), with the errors given under Data format. A
   bound relative to each run's maximum rather than each frame's gave errors in B_z of up to 30 per cent in late frames
   of the steepest run.

## Validation

Paper case (ρi/ρe = 10, p = 10, w_x = w_z = 1, t = 40):
- second order on the paper's grid reproduces the paper's field in the stored window to 1.9 × 10⁻¹¹ of its maximum,
  and the paper's crest analysis exactly (7 crests at z − z0 = 29.82 … 50.91, r_ex 0.4 → 4.8 w, 24.04°);
- fourth order on the rule grid (dx = 0.1, dz = 0.18, dt = 0.01): rms difference from a reference (fourth order on a
  grid twice as fine) along x = 0.4 w of 0.001 of the maximum, against 0.016 for fourth order and 0.057 for second order
  on the paper's grid;
- the converged crest analysis gives **9 crests** at z − z0 = 30.00, 32.36, 34.18, 35.73, 36.09, 37.18, 41.45, 46.18 and
  51.00, r_ex 0.3–0.5 → 4.6 w, opening angle 24.84° (25.18° on the rule grid, the difference coming from the grid
  quantisation of the crest positions and of r_ex). The crests lie 0.09–0.54 w ahead of the paper's, and two closely
  spaced extrema at 35.7 and 36.1 w, near z − z0 = V_gr,min t where long and short waves overlap, now exceed the
  10 per cent threshold. The exact modal solution gives the same 9 crests, so the paper's 7 crests reflect the
  numerical dispersion of the second-order scheme.

Corner cases (rms difference from the reference along x = 0.4 w / largest difference in the window, as fractions of the
reference's maximum):

| case | second order, paper grid | fourth order, paper grid | fourth order, rule grid |
|---|---|---|---|
| (a) narrow pulse w_x = w_z = 0.5, ρi/ρe = 10, p = 10, t = 40 (rule dx = 0.1, dz = 0.09) | 0.115 / 1.05 | 0.027 / 0.21 | 0.004 / 0.036 |
| (b) ρi/ρe = 40, p = 10, w = 1, t = 30 (rule dx = 0.1, dz = 0.18) | 0.034 / 0.34 | 0.009 / 0.089 | 0.0015 / 0.016 |
| (c) ρi/ρe = 40, p = 5, w = 1, t = 30 (rule = paper grid) | 0.045 / 0.48 | 0.004 / 0.030 | (same) |

Against the modal solution with exact dispersion (ρi/ρe = 10, w_x = w_z = 1, v_x at x = 0.4 w and z − z0 = 20, 50 and
70 w): rms difference 0.007–0.010 (p = 1) and 0.006–0.007 (p = 10) with the grid's scheme, against 0.06–0.37 and
0.05–0.30 with the paper's second-order scheme; fourth order on the paper's grid leaves 0.014–0.095 for p = 10 (the
unresolved profile transition, hence the steepness condition of the grid rule).

## Running or extending the grid

The solver (`qfp_grid_solver.py`), the script that ran the design batch by batch (`run_grid.py`) and a benchmark that
chooses how many runs to run side by side (`benchmark_solver.py`) are in the GitHub repository. The full grid took
51.4 hours on an 18-core laptop (Apple M5 Pro, eight runs at a time); a run took on average 0.2 min of one core on the
base grid and 1.6 min on a grid refined in both directions.

## Licence and citation

The data are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), the scripts under
the Apache License 2.0. How to cite the grid is given on its page on Harvard Dataverse and in `CITATION.cff` in the
GitHub repository. The viewer's wavelet power follows Torrence & Compo (1998, Bull. Amer. Meteor. Soc. 79, 61); wavelet
software was provided by C. Torrence and G. Compo, and is available at https://github.com/ct6502/wavelets.
