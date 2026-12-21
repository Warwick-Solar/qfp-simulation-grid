# QFP simulation grid: impulsively generated fast magnetoacoustic wave trains

A grid of 32 768 simulations of impulsively generated fast sausage wave trains guided by a field-aligned plasma slab
in the solar corona, for coronal seismology and for training data-driven methods. This repository holds the code that
ran the grid, the tools to read and view it, and a sample of 16 runs. The full grid (128 batch files, 189 GB) is
archived on Harvard Dataverse: [doi:10.7910/DVN/XXXXXX](https://doi.org/10.7910/DVN/XXXXXX) (placeholder: DOI to be added).

The model is that of Kolotkov, Luxton & Shepherd, *Dispersive widening of fast magnetoacoustic wave trains in the
solar corona* (MNRAS): the linear zero-β wave equation for the transverse velocity in a slab with the density profile
ρ0(x) = (ρi − ρe) sech²[(x/w)^p] + ρe, excited by a localised sausage pulse. The grid covers its four free
parameters:

| parameter | meaning | range |
|---|---|---|
| ρi/ρe | density contrast | 2–40 |
| p | steepness of the profile | 1–10 |
| w_x | transverse width of the pulse | 0.5–2 w |
| w_z | longitudinal width of the pulse | 0.5–4 w |

The runs are the points of a scrambled Sobol sequence, uniform in the logarithm of each parameter and rounded to three
significant figures.

## Quick start

```bash
git clone https://github.com/Warwick-Solar/qfp-simulation-grid.git
cd qfp-simulation-grid
python -m pip install -r requirements.txt
python example/example_read_batch.py          # run 0 of the sample: its summary, a frame of v_x and v_x against time
python viewer/qfp_grid_view.py sample_data    # the viewer, in the browser (Ctrl+C in the terminal stops it)
```

Reading only needs numpy, h5py and hdf5plugin; the example also needs matplotlib.

<details>
<summary><b>The viewer</b></summary>

The viewer runs a small web server on your own computer (it listens on 127.0.0.1 only) that reads the runs, straight
from the batch files, and shows them in the browser. Four sliders, one per parameter, choose the run: releasing a slider
opens the run nearest to the chosen value. The map shows one of six fields (the stored v_x and ξ_x; ρ′/ρe, the total
density, B_x/B0 and B_z/B0 derived from ξ_x) and can be played from t = 0 to 90 w/C_Ai; clicking on it shows the time
series at that point and its Morlet wavelet power.

<p align="center"><img src="docs/viewer_screenshot.png" width="560" alt="The viewer serving the full grid"></p>

*The viewer serving the full grid, 128 batches of 256 runs, with run 2 selected (ρi/ρe = 14, p = 2.29, w_x = 1.15w,
w_z = 0.621w). The map shows v_x at t = 40 w/C_Ai, normalised to its maximum in the displayed region and saturated at
±0.3; the circle marks the point x = 0.4w, z − z0 = 40w, whose time series and wavelet power are shown below, with the
time of the map marked by the vertical line.*

</details>

<details>
<summary><b>The sample and the full grid</b></summary>

`sample_data/` holds runs 0 to 15 of the grid in one batch file (93 MB). They are the first 16 runs of batch 0 of the
full grid, with identical run files, and the first 16 points of the Sobol sequence, so they already sample the whole
parameter space (each parameter's range, cut into 16 equal intervals, holds one of them before rounding).

The full grid ([doi:10.7910/DVN/XXXXXX](https://doi.org/10.7910/DVN/XXXXXX)) is stored as 128 batch files of 256 consecutive runs, `qfp_grid_batch<b>_runs<first>-<last>.tar`
(1.47–1.49 GB each), with `index.json` (all runs and their parameters) and `batches/batches.json` (size and SHA-256
checksum of every batch file). Each batch is itself a stratified sample of the parameter space, so any one batch is a
small grid, and batches 0 to k − 1 together form the design of 256k runs. The batch files are uncompressed tar files
(the runs inside are already compressed): the tools read the runs in place, and `tar -xf` unpacks a batch into plain
HDF5 files. Put downloaded batch files into one folder and pass that folder to the example (`BATCH`) or the viewer;
runs are then addressed by their number in the whole grid, as in the batch file names.

</details>

<details>
<summary><b>What a run holds</b></summary>

One HDF5 file per run, for the half x ≥ 0 and the wave train travelling towards +z (the solution is odd in x and the
two trains are identical):

- stored fields: the transverse velocity v_x and displacement ξ_x, for 0 ≤ x ≤ 30w and z − z0 from 0 to the end of the
  domain, every 0.5 w/C_Ai (0.25 w/C_Ai in runs on a refined grid), from t = 0 to 90 w/C_Ai;
- derived by the reader and the viewer from ξ_x: the density perturbation ρ′/ρe = −∂(ρ0ξ_x)/∂x, the magnetic field
  perturbations B_x/B0 = ∂ξ_x/∂z and B_z/B0 = −∂ξ_x/∂x, and, for pictures, the total density ρ0 + ρ′ with ρ′ scaled
  to 10 per cent of ρ0 on the slab axis;
- units: lengths in w (the slab half-width), speeds in the internal Alfvén speed C_Ai, times in w/C_Ai, densities in
  ρe; the amplitude is arbitrary, as the problem is linear;
- all parameters, grid steps, the run's numbers and the equations as attributes.

Each frame of v_x and ξ_x is divided by its maximum and compressed with SZ3, an error-bounded lossy compressor, with
bounds of 3 × 10⁻³ (v_x) and 10⁻⁴ (ξ_x) of the frame's maximum; reading the fields requires the `hdf5plugin` package.
Runs take 0.8–15.9 MB.

```python
import sys; sys.path.insert(0, 'reader')      # from the repository's folder; or copy reader/qfp_grid_read.py
import qfp_grid_read as qr
run = qr.load('sample_data', 2, verbose=True)   # run 2 of the grid, with a printed summary
vx = qr.field(run, 'vx')                        # v_x, all frames: array (n_t, n_x, n_z), float32
rho = qr.field(run, 'rho_prime', 80)            # rho'/rho_e at frame 80: (n_x, n_z)
full = qr.mirror_sausage(rho, 'rho_prime')      # extended to x < 0; coordinates run['x_full'], run['z']
```

</details>

<details>
<summary><b>Files</b></summary>

| folder, file | what it does |
|---|---|
| `reader/qfp_grid_read.py` | reader: loads a run from a batch file (without unpacking it), an unpacked batch, a folder of batches or a run file; computes the derived fields; extends fields to x < 0 by symmetry |
| `example/example_read_batch.py` | example: loads run N, prints its summary and plots v_x at one frame and against time at one point |
| `viewer/qfp_grid_view.py`, `viewer/qfp_grid_view.html` | viewer: a small web server on your own computer (127.0.0.1 only) that reads the runs and shows them in the browser: four parameter sliders, six fields, playback, and the time series and Morlet wavelet power at a chosen point |
| `solver/qfp_grid_solver.py` | solver: one call runs one simulation and writes its HDF5 file |
| `solver/run_grid.py` | generates the Sobol design and runs it batch by batch; `python solver/run_grid.py --plan` prints run times, sizes and memory without running anything |
| `solver/package_batches.py` | packs a finished batch into its tar file and records its checksum (used by `run_grid.py`); copies the reader, viewer, example and the README of the batches into every batch |
| `solver/benchmark_solver.py` | times the solver on your computer and recommends how many runs to run side by side |
| `sample_data/` | the 16-run sample, its indexes, and `make_sample_batch.py`, which made it from batch 0 of the full grid |
| `docs/README_in_batches.md` | the README packed into every batch file: the model, numerics, data format, accuracy and viewer in detail |
| `docs/viewer_screenshot.png` | the screenshot shown under The viewer |

Inside every batch file the reader, viewer, example and README lie together in one folder; the scripts work in either
arrangement.

</details>

<details>
<summary><b>Running or extending the grid</b></summary>

`python solver/run_grid.py` runs the design set in its parameter block (`N_RUNS`, `SEED`, `BATCH`, `OUT_DIR`, `N_PROCS`,
`N_THREADS`), skips finished batches and runs, and can be stopped and restarted. Doubling `N_RUNS` with the same seed
extends the grid: the existing runs are the first half of the new design. Numba, if installed, compiles the time step
(4 times faster on one core of the author's laptop, 20 times with 16 threads); without it a NumPy path gives
bitwise identical results. The full grid took 51.4 hours on that laptop (Apple M5 Pro, 18 cores, eight runs at a
time).

Numerics, briefly: fourth-order finite differences in x and z with leapfrog time stepping; the grid is refined for
narrow pulses and steep profiles; the domain scales with the external Alfvén speed so that no reflection from the
outer boundaries enters the stored region before t = 90 w/C_Ai. Details and accuracy tests are in
`docs/README_in_batches.md` and in the accompanying paper.

</details>

<details>
<summary><b>Citing</b></summary>

If you use the grid or the code, please cite the accompanying paper (Kolotkov, *Solar Physics*, in preparation;
reference to be added) and the Dataverse dataset ([doi:10.7910/DVN/XXXXXX](https://doi.org/10.7910/DVN/XXXXXX), placeholder); `CITATION.cff` holds the details. Please cite
Kolotkov, Luxton & Shepherd (MNRAS) for the model.

</details>

<details>
<summary><b>Licence</b></summary>

Code: Apache License 2.0, see `LICENSE`. Data in `sample_data/` and on Dataverse: Creative Commons Attribution 4.0
International (CC BY 4.0).

</details>

<details>
<summary><b>Acknowledgements</b></summary>

The viewer computes wavelet power with the algorithm of Torrence & Compo (1998, Bull. Amer. Meteor. Soc. 79, 61);
wavelet software was provided by C. Torrence and G. Compo, and is available at
https://github.com/ct6502/wavelets.

</details>

## Authors

Dmitrii Kolotkov, Centre for Fusion, Space and Astrophysics, University of Warwick
([D.Kolotkov.1@warwick.ac.uk](mailto:D.Kolotkov.1@warwick.ac.uk)), with the assistance of Claude (Anthropic).
