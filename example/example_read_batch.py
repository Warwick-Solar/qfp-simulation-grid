"""Example: read one run of a downloaded batch of the QFP simulation grid and plot its transverse velocity.

==============================================================================================================
  BEFORE THE FIRST RUN, install the packages once:     pip install numpy h5py hdf5plugin matplotlib
  (hdf5plugin decompresses the fields; without it the files open but the fields cannot be read)
==============================================================================================================

Run:  python example_read_batch.py      (or the run button of an editor)

qfp_grid_read.py must be in the same folder as this script (both are inside every batch file) or, in the GitHub
repository, in ../reader.
1. load run number N of BATCH (a downloaded .tar file, read as it is, the folder of an unpacked batch,
   or a folder of batches) and print a summary of it;
2. read v_x for all frames, and extend it to the full domain, x = -30 to 30 w, by its symmetry in x;
3. plot frame FRAME and v_x against time at the point (X_POINT, Z_POINT).
"""
import os, sys
try:
    import numpy as np
    import h5py, hdf5plugin                  # noqa: F401  (hdf5plugin: SZ3 decompression)
    import matplotlib.pyplot as plt
except ImportError as err:
    sys.exit(f'\nMissing package: {err.name}. Install once:\n\n'
             f'    pip install numpy h5py hdf5plugin matplotlib\n')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'reader')]    # the reader: here (in a batch) or ../reader (repository)
import qfp_grid_read as qr

# ------------------------------------------------- PARAMETERS -----------------------------------------------
BATCH = '../sample_data'       # a batch (its .tar file or unpacked folder) or a folder of batches,
                               # relative to this script's folder (None: this folder)
N = 0                          # run number: 0 to 255 in a batch; in a folder of batches, its number in the
                               # whole grid (0 to 32767, as in the batch file names)
FRAME = 100                    # frame number: 0 is the initial pulse (the summary gives the frame interval)
X_POINT, Z_POINT = 0.4, 40.0   # point of the time series (x, z - z0), in w
# ------------------------------------------------------------------------------------------------------------

# 1. RUN LOADING: run number N, and a summary of it
run = qr.load(os.path.join(HERE, BATCH or ''), N, verbose=True)

# 2. FIELD READING: v_x for all frames, an array (frames, x, z), and its extension to the full domain.
#    The other fields are read the same way: 'xi_x' (displacement), 'rho_prime' (rho'/rho_e),
#    'rho_total' (rho_0 + rho', with rho' = 10 % of rho_0 on the axis), 'bx' (B_x/B_0), 'bz' (B_z/B_0);
#    each is mirrored with its own name,
#    e.g. rho = qr.mirror_sausage(qr.field(run, 'rho_prime'), 'rho_prime')
vx_stored = qr.field(run, 'vx')           # the stored half: x = run['x'], 0 to 30 w
vx = qr.mirror_sausage(vx_stored, 'vx')   # the full domain: x = run['x_full'], -30 to 30 w (v_x is odd in x)
x, z, t = run['x_full'], run['z'], run['t']

# 3. PLOTTING: frame FRAME (x = -10 to 10 w, as in the viewer), and v_x against time at (X_POINT, Z_POINT)
j, k = np.argmin(np.abs(x - X_POINT)), np.argmin(np.abs(z - Z_POINT))
shown = np.abs(vx[FRAME][np.abs(x) <= 10])                   # |v_x| in the range shown, |x| <= 10 w
peak = shown.max()                                           # its maximum
s = 0.3 * peak                                               # colours saturated at 0.3 of peak
zmax = z[(shown > 0.03 * peak).any(axis=0)][-1] + 10         # 10 w past the last z where |v_x| > 3 % of peak
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), constrained_layout=True)
im = a1.pcolormesh(z, x, vx[FRAME], cmap='RdBu_r', vmin=-s, vmax=s)       # the 2D image of v_x
fig.colorbar(im, ax=a1)
a1.hlines([-1, 1], 0, zmax, colors='k', linestyles='--', lw=0.8)        # the waveguide: x = -w and w
a1.plot(z[k], x[j], 'ko', mfc='w')
a1.set(xlim=(0, zmax), ylim=(-10, 10), xlabel='(z - z0)/w', ylabel='x/w',
       title=f'v_x at frame {FRAME}: t = {t[FRAME]:g} w/C_Ai')
a2.plot(t, vx[:, j, k], 'k.-')
a2.axvline(t[FRAME])
a2.set(xlabel='t (w/C_Ai)', ylabel=f'v_x at x = {x[j]:g} w, z - z0 = {z[k]:.3g} w')
plt.show()                                                   # or plt.savefig('example.png', dpi=200)
