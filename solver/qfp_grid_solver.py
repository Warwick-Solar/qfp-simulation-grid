"""Quarter-domain solver for the QFP simulation grid (sausage symmetry).

Physics and conventions as in the paper "Dispersive widening of fast magnetoacoustic wave trains in the solar corona"
(Kolotkov, Luxton & Shepherd, MNRAS) and its solver code/solver2d.py:
    (1/C_A^2(x)) d2v/dt2 = d2v/dx2 + d2v/dz2,     v = v_x (transverse velocity),
    rho0(x) = (rho_i - rho_e) sech^2[(x/w)^p] + rho_e,     C_A^2(x)/C_Ai^2 = rho_i/rho0(x).
Units: w = 1, C_Ai = 1 (times in w/C_Ai), rho_e = 1.  z below means z - z0 (distance from the pulse centre).
Initial condition (sausage pulse): v = (x/w_x) exp(-x^2/w_x^2 - z^2/w_z^2), dv/dt = 0.

Quarter domain: the solution is odd in x and even in z - z0, so only x >= 0, z - z0 >= 0 is computed, with
v = 0 at x = 0 (odd symmetry), dv/dz = 0 at z - z0 = 0 (even symmetry) and v = 0 at x = Lx, z - z0 = Lz (reflecting outer
boundaries, as in the paper; the domain is large enough that no reflected wave reaches the stored window before t_end).
Symmetries and outer boundaries are imposed through two layers of ghost points.

Discretisation: centred differences in space, of second order (order = 2, as in the paper's solver) or fourth order
(order = 4, default since 16 Dec 2026: much smaller numerical dispersion, see results/validation/README.md), leapfrog in
time with the first step from dv/dt(0) = 0. Base grid dx = 0.2, dz = 400/2200 = 2/11 (the paper's grid points), refined
by powers of two (grid_rule): dx = 0.2/n_x, dz = (2/11)/n_z with n = 2^ceil(log2(1/s)) for a scale s < 1, where
s = min(w_x, P_STEEP/p) in x and s = w_z in z. Narrow pulses need the finer grid to resolve the pulse; steep profiles
(p > P_STEEP = 7) need it to resolve the transition at x = w, which at p = 10 is only ~0.2 w wide (with dx = 0.2 the
phase of the train drifts by up to ~0.5 rad by z - z0 = 70 w; see results/validation/README.md). dt = 0.02, halved until
the Courant number C_Ae dt sqrt(1/dx^2 + 1/dz^2) <= 0.5 (the leapfrog limit is 1 for order 2, 0.87 for order 4), and
at most 0.02/max(n_x, n_z) on refined grids, so that the window interval 0.5/max(n_x, n_z) is a multiple of dt.
The domain grows with C_Ae = sqrt(rho_i/rho_e). Only the region that the waves can have reached (pulse extent + C_Ae t +
margin) is updated at each step; outside it the field is zero to round-off.

Stored fields (file format 3, 17 Dec 2026): v_x and the displacement xi_x = int v_x dt (accumulated by the trapezoidal
rule at every step) in the window 0 <= x <= x_win, 0 <= z - z0 <= Lz. Everything else follows from xi_x (zero beta,
v_z = 0):
    rho' = -d(rho0 xi_x)/dx,    rho'/rho0,    B_x/B0 = d xi_x/dz,    B_z/B0 = -d xi_x/dx
(Kupriyanova et al. 2022, Radiophys. Quantum Electron. 65, 263, eqs. 3-5), computed by qfp_grid_read.py with
fourth-order differences (see derived_quantities in each file). The maxima of all six fields in each stored frame are
computed here from the full-precision solution and stored as *_absmax.
Compression: each frame of v_x and xi_x is divided by its maximum (vx_absmax, xi_x_absmax) and the normalised fields are
compressed with SZ3 (error-bounded lossy compression, through the HDF5 filter of the hdf5plugin package) with absolute
bounds SZ3_BOUNDS, i.e. bounds relative to each frame's own maximum (3e-3 for v_x, 1e-4 for xi_x, whose x-derivatives
give the density and B_z). Chunks hold all frames and up to CHUNK_Z points in z. In runs refined in x (dx = 0.2/n_x),
the window beyond x = X_SPLIT is stored at every n_x-th point, i.e. at the base spacing 0.2 w, so that no part of any run
is stored more coarsely than the paper's grid; qfp_grid_read.py restores the full grid by cubic interpolation.
The frames are kept at full precision in temporary files (tmp_dir, the system's temporary folder by default) during the
run and compressed at the end. Reading needs hdf5plugin as well as h5py (pip install hdf5plugin).

Speed: the time step is done by a compiled Numba kernel (one pass over the grid per step, rows split over threads) when
Numba is installed (pip install numba), and by NumPy array operations otherwise. Both give the same field to round-off.
set_threads(n) sets the number of threads of the Numba kernel.
"""
import math, os, time, datetime
import numpy as np

try:
    import numba as _nb
    HAVE_NUMBA = True
except ImportError:                                      # the NumPy path is used
    HAVE_NUMBA = False

CODE_VERSION = 'qfp_grid_solver 0.4 (17 Dec 2026)'
FILE_FORMAT = ('qfp_grid window 3: vx and xi_x, each frame divided by its maximum, SZ3 error-bounded compression; '
               'outer region at the base spacing in runs refined in x')   # run_grid.py re-runs older files
SZ3_BOUNDS = {'vx': 3e-3, 'xi_x': 1e-4}   # absolute SZ3 bounds on the normalised fields = bounds relative to each frame's maximum
X_SPLIT = 2.0                             # in runs refined in x, x > X_SPLIT is stored at the base spacing DX0 (None: never)
CHUNK_Z = 512                             # chunk length in z (chunks hold all frames)
DERIVED = ("rho_prime = -d(rho0 xi_x)/dx; rho_prime_rel = rho_prime/rho0; bx = B_x/B0 = d xi_x/dz; "
           'bz = B_z/B0 = -d xi_x/dx. Fourth-order centred differences on the stored grid, with ghost points from the '
           'symmetries (xi_x odd in x about x = 0, even in z about z = 0) and fourth-order one-sided differences at the '
           'last two points in x (x = x_win) and z (z = Lz); see qfp_grid_read.py.')


def round_mantissa(a, bits=12):
    """float32 copy of a with the mantissa rounded to `bits` bits (round half up in magnitude; sign and exponent kept,
    so every value keeps a relative precision of 2^-(bits+1)). bits >= 23 returns plain float32."""
    a = np.ascontiguousarray(a, dtype=np.float32)
    if bits >= 23:
        return a
    drop = 23 - bits
    u = a.view(np.uint32) + np.uint32(1 << (drop - 1))
    u &= np.uint32((0xFFFFFFFF << drop) & 0xFFFFFFFF)
    return u.view(np.float32)


def _ddx_odd(F, h, n):
    """Fourth-order d/dx of a field odd in x about row 0, at rows 0 .. n-1 (F needs rows 0 .. n+1)."""
    Fe = np.concatenate([-F[2:0:-1], F[:n + 2]], axis=0)          # rows -2, -1, 0, ..., n+1
    return (Fe[0:n] - 8 * Fe[1:n + 1] + 8 * Fe[3:n + 3] - Fe[4:n + 4]) / (12 * h)


def _ddz_even(F, h):
    """Fourth-order d/dz of a field even in z about column 0; one-sided at the last two columns."""
    Fe = np.concatenate([F[:, 2:0:-1], F], axis=1)
    n = F.shape[1]
    d = np.empty_like(F)
    d[:, :n - 2] = (Fe[:, 0:n - 2] - 8 * Fe[:, 1:n - 1] + 8 * Fe[:, 3:n + 1] - Fe[:, 4:n + 2]) / (12 * h)
    d[:, n - 2] = (3 * F[:, n - 1] + 10 * F[:, n - 2] - 18 * F[:, n - 3] + 6 * F[:, n - 4] - F[:, n - 5]) / (12 * h)
    d[:, n - 1] = (25 * F[:, n - 1] - 48 * F[:, n - 2] + 36 * F[:, n - 3] - 16 * F[:, n - 4] + 3 * F[:, n - 5]) / (12 * h)
    return d
DX0 = 0.2
DZ0 = 400.0 / 2200.0          # = 2/11, as in the paper
P_STEEP = 7.0                 # profiles with p > P_STEEP get dx <= 0.2 P_STEEP / p
G = 2                         # ghost layers


if HAVE_NUMBA:
    @_nb.njit(parallel=True, cache=True)
    def _step_kernel(v, vp, U, A, B, C, jA, kA, Nx, Nz, order, track, half_dt):
        """One leapfrog step on the padded arrays: ghost points of v (the field at t_n), then
        vp <- W(v) - vp (v at t_{n+1}) at rows 1..jA-1, columns 0..kA-1, and U += (v_n + v_{n+1}) dt/2.
        Same operations and order as QuarterSolver._W / step (NumPy path)."""
        nxp, nzp = v.shape
        for i in range(1, 3):                            # odd in x at x = 0 and x = Lx
            for k in range(nzp):
                v[2 - i, k] = -v[2 + i, k]
                v[2 + Nx + i, k] = -v[2 + Nx - i, k]
            for j in range(nxp):                         # even in z at z = 0, odd at z = Lz
                v[j, 2 - i] = v[j, 2 + i]
                v[j, 2 + Nz + i] = -v[j, 2 + Nz - i]
        for jj in _nb.prange(jA - 1):
            gj = jj + 3                                  # row j = jj + 1, padded index j + 2
            a = A[jj]; b = B[jj]; c = C[jj]
            for k in range(kA):
                gk = k + 2
                cur = v[gj, gk]
                if order == 4:
                    lx = ((v[gj + 1, gk] + v[gj - 1, gk]) * 16.0 - (v[gj + 2, gk] + v[gj - 2, gk])) * a
                    lz = ((v[gj, gk + 1] + v[gj, gk - 1]) * 16.0 - (v[gj, gk + 2] + v[gj, gk - 2])) * b
                else:
                    lx = (v[gj + 1, gk] + v[gj - 1, gk]) * a
                    lz = (v[gj, gk + 1] + v[gj, gk - 1]) * b
                new = ((lx + lz) + cur * c) - vp[gj, gk]
                vp[gj, gk] = new
                if track:
                    U[jj + 1, k] += (cur + new) * half_dt


def set_threads(n):
    """Number of threads of the Numba kernel (no effect without Numba). Returns the number set."""
    if not HAVE_NUMBA:
        return 1
    n = max(1, min(int(n), _nb.config.NUMBA_NUM_THREADS))
    _nb.set_num_threads(n)
    return n


def refinement(w):
    """Power-of-two grid refinement for a pulse of width w (in w units): 1 for w >= 1, 2 for 0.5 <= w < 1, ..."""
    return 1 if w >= 1 - 1e-9 else 2 ** int(math.ceil(math.log2(1.0 / w) - 1e-9))


def grid_rule(p, wx, wz):
    """Refinement factors (n_x, n_z) of the base grid for profile steepness p and pulse widths wx, wz."""
    return refinement(min(wx, P_STEEP / p)), refinement(wz)


def domain_for(R, p, wx, wz, t_end=90.0, x_win=30.0, margin=5.0, dt_max=0.02, courant_max=0.5, refine=None):
    """Domain size, grid and time step for density contrast R = rho_i/rho_e, steepness p and pulse widths wx, wz.
    refine = (n_x, n_z) replaces the grid rule (for convergence tests only)."""
    cae = math.sqrt(R)                                   # fastest speed in the domain (C_A <= C_Ae)
    nx, nz = grid_rule(p, wx, wz) if refine is None else refine
    dx, dz = DX0 / nx, DZ0 / nz
    # a signal leaving the pulse must travel to x = Lx and back to x = x_win: 2 Lx - ext_x - x_win > C_Ae t_end
    Lx = 0.5 * (cae * t_end + x_win) + 3.0 * wx + margin
    Lz = cae * t_end + 3.0 * wz + margin                 # the front never reaches z - z0 = Lz before t_end
    Nx, Nz = int(math.ceil(Lx / dx)), int(math.ceil(Lz / dz))
    kk = math.sqrt(1.0 / dx**2 + 1.0 / dz**2)
    dt = dt_max / max(nx, nz)                            # the window is saved every 0.5/max(n_x, n_z): keep it a multiple of dt
    while cae * dt * kk > courant_max + 1e-12:
        dt /= 2.0
    return dict(R=R, cae=cae, nx=nx, nz=nz, Nx=Nx, Nz=Nz, Lx=Nx * dx, Lz=Nz * dz, dx=dx, dz=dz, dt=dt,
                courant=cae * dt * kk, t_end=t_end, x_win=x_win)


def estimated_seconds(R, p, wx, wz, order=4, t_end=90.0, backend='auto'):
    """Rough run time of one run on Dmitrii's Mac (one core), file writing included. NumPy: calibrated on the
    second-order test round of 14 Dec 2026 (rho_i/rho_e = 40: 141 s for 1538 x 3175 points x 9000 steps), fourth order
    measured 1.8x slower per step. Numba: 0.15 x the NumPy time (three full runs in Claude's sandbox, 16 Dec 2026:
    0.11-0.16, the larger ratio for the largest run, where memory traffic limits the speed)."""
    D = domain_for(R, p, wx, wz, t_end=t_end)
    t = 141.0 / (1538 * 3175 * 9000) * D['Nx'] * D['Nz'] * round(t_end / D['dt']) * (1.8 if order == 4 else 1.0)
    numba = HAVE_NUMBA if backend == 'auto' else backend == 'numba'
    return t * (0.15 if numba else 1.0)


class QuarterSolver:
    def __init__(self, R, p, wx, wz, Nx, Nz, dx=DX0, dz=DZ0, dt=0.02, order=4, active=True, density=True,
                 front_margin=10.0, backend='auto'):
        assert order in (2, 4) and backend in ('auto', 'numba', 'numpy')
        if backend == 'numba' and not HAVE_NUMBA:
            raise ImportError('backend numba requested but Numba is not installed (pip install numba)')
        self.backend = 'numba' if (backend == 'auto' and HAVE_NUMBA) else ('numpy' if backend == 'auto' else backend)
        self.R, self.p, self.wx, self.wz, self.dx, self.dz, self.dt, self.order = R, p, wx, wz, dx, dz, dt, order
        self.Nx, self.Nz, self.active, self.track_density = Nx, Nz, active, density
        self.x = np.arange(Nx + 1) * dx
        self.z = np.arange(Nz + 1) * dz
        with np.errstate(over='ignore'):
            self.rho0 = (R - 1.0) / np.cosh(self.x**p)**2 + 1.0
        c2 = (R / self.rho0)[1:Nx, None]                   # C_A^2 / C_Ai^2 at the updated rows j = 1 .. Nx-1
        if order == 2:
            self.A = c2 * dt**2 / dx**2; self.B = c2 * dt**2 / dz**2
            self.C = 2.0 - 2.0 * (self.A + self.B)
        else:
            self.A = c2 * dt**2 / (12 * dx**2); self.B = c2 * dt**2 / (12 * dz**2)
            self.C = 2.0 - 30.0 * (self.A + self.B)
        self.A1, self.B1, self.C1 = (np.ascontiguousarray(a[:, 0]) for a in (self.A, self.B, self.C))
        self.cae = math.sqrt(R)
        self.R0 = 8.0 * max(wx, wz)                         # initial pulse support (exp(-64) ~ 1e-28)
        self.front_margin = front_margin
        X, Z = self.x[:, None], self.z[None, :]
        v0 = (X / wx) * np.exp(-X**2 / wx**2) * np.exp(-Z**2 / wz**2)
        v0[self.x > self.R0, :] = 0.0; v0[:, self.z > self.R0] = 0.0
        v0[0, :] = 0.0; v0[-1, :] = 0.0; v0[:, -1] = 0.0
        # padded arrays: v[j, k] is stored at [G + j, G + k]
        self.vp = np.zeros((Nx + 1 + 2 * G, Nz + 1 + 2 * G)); self.vp[G:G + Nx + 1, G:G + Nz + 1] = v0
        self.v = np.zeros_like(self.vp)
        self.buf = [np.zeros((Nx - 1, Nz)) for _ in range(4)]
        self.U = np.zeros((Nx + 1, Nz + 1)) if density else None
        self._U = self.U if density else np.zeros((1, 1))  # placeholder for the kernel
        jA, kA = self.bounds(dt)
        W = self._W(self.vp, jA, kA)                       # first step from dv/dt(0) = 0: v1 = W(v0)/2
        np.multiply(W, 0.5, out=self.v[G + 1:G + jA, G:G + kA])
        if density:
            self._accumulate(jA, kA)
        if self.backend == 'numba':
            self.buf = None                                 # work arrays of the NumPy path, not needed any more
        self.n = 1

    @property
    def t(self):
        return self.n * self.dt

    def field(self, which='v'):
        """Unpadded view of the current (v) or previous (vp) field."""
        a = self.v if which == 'v' else self.vp
        return a[G:G + self.Nx + 1, G:G + self.Nz + 1]

    def bounds(self, t):
        """Index limits (exclusive) of the region updated for time t: rows 1 .. jA-1, columns 0 .. kA-1."""
        if not self.active:
            return self.Nx, self.Nz
        r = self.R0 + self.cae * t + self.front_margin
        jA = min(self.Nx, int(math.ceil(r / self.dx)) + 2)
        kA = min(self.Nz, int(math.ceil(r / self.dz)) + 2)
        return jA, kA

    def _ghosts(self, P):
        """Ghost points: odd in x about x = 0 and about x = Lx (v = 0 there), even in z about z = 0, odd about z = Lz."""
        Nx, Nz = self.Nx, self.Nz
        for i in (1, 2):
            P[G - i, :] = -P[G + i, :]
            P[G + Nx + i, :] = -P[G + Nx - i, :]
            P[:, G - i] = P[:, G + i]
            P[:, G + Nz + i] = -P[:, G + Nz - i]

    def _W(self, P, jA, kA):
        """W = 2 v + dt^2 C_A^2 lap(v) at rows 1..jA-1, columns 0..kA-1."""
        self._ghosts(P)
        n, m = jA - 1, kA
        T1, T2, T3, T4 = (b[:n, :m] for b in self.buf)
        A, B, C = self.A[:n], self.B[:n], self.C[:n]
        r = lambda s: slice(G + 1 + s, G + jA + s)          # rows j = 1..jA-1 shifted by s
        c = lambda s: slice(G + s, G + kA + s)              # columns k = 0..kA-1 shifted by s
        if self.order == 2:
            np.add(P[r(1), c(0)], P[r(-1), c(0)], out=T1); T1 *= A
            np.add(P[r(0), c(1)], P[r(0), c(-1)], out=T2); T2 *= B
            T1 += T2
        else:
            np.add(P[r(2), c(0)], P[r(-2), c(0)], out=T2)
            np.add(P[r(1), c(0)], P[r(-1), c(0)], out=T1); T1 *= 16.0; T1 -= T2; T1 *= A
            np.add(P[r(0), c(2)], P[r(0), c(-2)], out=T3)
            np.add(P[r(0), c(1)], P[r(0), c(-1)], out=T2); T2 *= 16.0; T2 -= T3; T2 *= B
            T1 += T2
        np.multiply(P[r(0), c(0)], C, out=T4)
        T1 += T4
        return T1

    def _accumulate(self, jA, kA):
        """xi += dt (v_old + v_new)/2 with v_old = self.vp, v_new = self.v."""
        T = self.buf[3][:jA - 1, :kA]
        np.add(self.vp[G + 1:G + jA, G:G + kA], self.v[G + 1:G + jA, G:G + kA], out=T)
        T *= 0.5 * self.dt
        self.U[1:jA, :kA] += T

    def step(self):
        jA, kA = self.bounds(self.t + self.dt)
        if self.backend == 'numba':
            _step_kernel(self.v, self.vp, self._U, self.A1, self.B1, self.C1, jA, kA, self.Nx, self.Nz, self.order,
                         self.track_density, 0.5 * self.dt)
            self.vp, self.v = self.v, self.vp
            self.n += 1
            return
        W = self._W(self.v, jA, kA)
        new = self.vp                                      # holds v_{n-1}; overwritten by v_{n+1}
        s = (slice(G + 1, G + jA), slice(G, G + kA))
        np.subtract(W, new[s], out=new[s])
        self.vp, self.v = self.v, new
        if self.track_density:
            self._accumulate(jA, kA)
        self.n += 1

    def density(self, nx):
        """rho' = -d(rho0 xi)/dx at rows 0..nx-1 (all z); rho0 xi is odd in x."""
        F = self.rho0[:nx + 2, None] * self.U[:nx + 2, :]
        Fe = np.concatenate([-F[2:0:-1], F], axis=0)        # rows -2, -1, 0, 1, ..., nx+1
        o = 2                                               # index of row 0 in Fe
        if self.order == 2:
            d = (Fe[o + 1:o + nx + 1] - Fe[o - 1:o + nx - 1]) / (2 * self.dx)
        else:
            d = (Fe[o - 2:o + nx - 2] - 8 * Fe[o - 1:o + nx - 1] + 8 * Fe[o + 1:o + nx + 1] - Fe[o + 2:o + nx + 2]) / (12 * self.dx)
        return -d

    def density_axis(self, cols=slice(None)):
        """rho' on the slab axis x = 0 (all z, or the columns cols)."""
        F1 = self.rho0[1] * self.U[1, cols]
        if self.order == 2:
            return -F1 / self.dx
        F2 = self.rho0[2] * self.U[2, cols]
        return -(16 * F1 - 2 * F2) / (12 * self.dx)


def run_file_name(R, p, wx, wz):
    return f'rho{R:g}_p{p:g}_wx{wx:g}_wz{wz:g}.h5'


DIAG_DT, DIAG_X, DIAG_Z = 0.04, 0.4, (20.0, 45.0, 70.0)   # in-memory series for the window cadence check (not stored)


def outer_split(nxw, dx, n_x, x_split=X_SPLIT):
    """Index of the last inner point and the stride of the outer region in a window of nxw points (spacing dx) of a run
    refined by n_x in x: (i_split, stride), or (None, 1) when the window is stored at every point. The outer region
    x >= x[i_split] is stored at every stride-th point (stride = n_x, i.e. the base spacing DX0) and ends on the last
    point of the window; i_split is the point nearest x_split for which this holds."""
    if x_split is None or n_x <= 1:
        return None, 1
    i = int(round(x_split / dx))
    i += (nxw - 1 - i) % n_x
    return i, int(n_x)


def run_to_file(path, R, p, wx, wz, t_end=90.0, dt_window=0.5, x_win=30.0, window_z_stride=2, order=4, verbose=True,
                backend='auto', sz3_bounds=None, x_split=X_SPLIT, chunk_z=CHUNK_Z, tmp_dir=None):
    """Run one simulation and write it to the HDF5 file `path` (via path + '.part', renamed when complete).
    dt_window and the window z-stride refer to the base grid; for refined grids the window is saved n times more often
    (n = max(n_x, n_z)) and the stride is kept in grid points, so the output resolves what the simulation resolves.
    Cadence check: v_x at x = 0.4 and rho' at x = 0 are kept in memory every 0.04 at z - z0 = 20, 45, 70; the share of
    their variance above the Nyquist frequency of the window interval is stored as window_cadence_aliasing.
    File format 3: the window frames of v_x and xi_x are kept at full precision (float32) in temporary files in tmp_dir
    during the run; at the end each frame is divided by its maximum and the normalised fields are compressed with SZ3
    (sz3_bounds, default SZ3_BOUNDS), in chunks of all frames x chunk_z points in z. In runs refined in x the region
    beyond x_split is stored at the base spacing DX0 (outer_split)."""
    import h5py, shutil, tempfile
    try:
        import hdf5plugin
    except ImportError:
        raise ImportError('file format 3 needs the hdf5plugin package for SZ3 compression: pip install hdf5plugin')
    bounds = dict(SZ3_BOUNDS, **(sz3_bounds or {}))
    D = domain_for(R, p, wx, wz, t_end=t_end, x_win=x_win)
    dt, nref = D['dt'], max(D['nx'], D['nz'])
    dtw = dt_window / nref
    n_win, n_diag, n_end = round(dtw / dt), round(DIAG_DT / dt), round(t_end / dt)
    assert abs(n_win * dt - dtw) < 1e-9 and abs(n_diag * dt - DIAG_DT) < 1e-9 and abs(n_end * dt - t_end) < 1e-9, \
        'output intervals must be multiples of dt'
    S = QuarterSolver(R, p, wx, wz, D['Nx'], D['Nz'], dx=D['dx'], dz=D['dz'], dt=dt, order=order, backend=backend)
    nxw = int(round(x_win / S.dx)) + 1
    zs = window_z_stride
    jd = int(np.argmin(np.abs(S.x - DIAG_X)))              # x = 0.4 is a grid point of every grid (dx = 0.2/n)
    kd = [int(np.argmin(np.abs(S.z - z))) for z in DIAG_Z if z < S.z[-1]]
    t_w = np.arange(0, n_end + 1, n_win) * dt
    t_d = np.arange(0, n_end + 1, n_diag) * dt
    nt, nzw = len(t_w), len(S.z[::zs])
    i_split, stride = outer_split(nxw, S.dx, D['nx'], x_split)
    diag_vx = np.zeros((len(t_d), len(kd))); diag_rho = np.zeros((len(t_d), len(kd)))
    NAMES = ('vx', 'xi_x', 'rho_prime', 'rho_prime_rel', 'bx', 'bz')
    absmax = {k: np.zeros(nt) for k in NAMES}
    tmp = path + '.part'
    t0 = time.time()
    tdir = tempfile.mkdtemp(prefix='qfp_grid_', dir=tmp_dir)
    try:
        buf = {k: np.lib.format.open_memmap(os.path.join(tdir, k + '.npy'), mode='w+', dtype=np.float32,
                                            shape=(nt, nxw, nzw)) for k in ('vx', 'xi_x')}
        v0 = S.field('vp')                                   # t = 0 (after the first step v(0) is the previous field)
        diag_vx[0] = v0[jd, kd]
        buf['vx'][0] = v0[:nxw, ::zs]; buf['xi_x'][0] = 0.0; absmax['vx'][0] = np.abs(v0[:nxw]).max()
        iw = il = 1
        t_print = 0.0
        while True:                                          # here S.v is the field at t = S.n dt
            v = S.field('v')
            if S.n % n_diag == 0:
                diag_vx[il] = v[jd, kd]; diag_rho[il] = S.density_axis(kd); il += 1
            if S.n % n_win == 0:
                U = S.U[:nxw + 2]
                buf['vx'][iw] = v[:nxw, ::zs]
                buf['xi_x'][iw] = U[:nxw, ::zs]
                rho = S.density(nxw)
                for k_, a_ in (('vx', v[:nxw]), ('xi_x', U[:nxw]), ('rho_prime', rho),
                               ('rho_prime_rel', rho / S.rho0[:nxw, None]), ('bx', _ddz_even(U[:nxw], S.dz)),
                               ('bz', -_ddx_odd(U, S.dx, nxw))):
                    absmax[k_][iw] = np.abs(a_).max()
                iw += 1
            if S.n >= n_end:
                break
            S.step()
            if verbose and S.t >= t_print + 10.0 - 1e-9:
                t_print = S.t
                print(f'  {os.path.basename(path)}: t = {S.t:5.1f} / {t_end:g}  ({time.time() - t0:6.1f} s)', flush=True)
        assert iw == nt and il == len(t_d)
        t_run = time.time() - t0
        x_w, z_w, rho0_w = S.x[:nxw].copy(), S.z[::zs].copy(), S.rho0[:nxw].copy()
        backend_used, dx_w = S.backend, S.dx
        del S                                                # free the solver's arrays before compressing

        with h5py.File(tmp, 'w') as f:
            a = f.attrs
            a['title'] = 'Impulsively generated fast sausage wave train in a zero-beta plasma slab (QFP simulation grid)'
            a['rho_ratio'] = float(R); a['p'] = float(p); a['w_x'] = float(wx); a['w_z'] = float(wz)
            a['symmetry'] = 'sausage'
            a['equation'] = ('(1/C_A^2(x)) d2v_x/dt2 = d2v_x/dx2 + d2v_x/dz2; '
                             'rho0(x) = (rho_i - rho_e) sech^2[(x/w)^p] + rho_e')
            a['initial_condition'] = 'v_x = (x/w_x) exp(-x^2/w_x^2 - (z-z0)^2/w_z^2), dv_x/dt = 0'
            a['units'] = ('lengths in w (slab half-width), speeds in C_Ai, times in w/C_Ai, density in rho_e; '
                          'amplitude arbitrary (linear)')
            a['coordinates'] = ('x across the slab (x >= 0 stored), z = distance from the pulse centre z0 along the '
                                'field (z >= 0 stored)')
            a['symmetry_note'] = ('v_x, xi_x and B_x are odd in x; rho_prime, rho_prime/rho0 and B_z are even in x; '
                                  'all fields are even in z (two identical trains travel in +z and -z)')
            a['file_format'] = FILE_FORMAT; a['derived_quantities'] = DERIVED
            a['compression'] = (f"each frame of vx and xi_x divided by its maximum (window/vx_absmax, "
                                f"window/xi_x_absmax), then SZ3 (hdf5plugin {hdf5plugin.version}) with absolute error "
                                f"bounds {bounds['vx']:g} (vx) and {bounds['xi_x']:g} (xi_x) on the normalised fields; "
                                f"chunks of all frames x {chunk_z} points in z; read with h5py after 'import hdf5plugin'")
            a['sz3_bound_vx'] = bounds['vx']; a['sz3_bound_xi_x'] = bounds['xi_x']
            a['C_Ae'] = D['cae']; a['dx'] = D['dx']; a['dz'] = D['dz']; a['dt'] = dt; a['courant'] = D['courant']
            a['order'] = order; a['refinement_x'] = D['nx']; a['refinement_z'] = D['nz']
            a['Lx'] = D['Lx']; a['Lz'] = D['Lz']; a['t_end'] = t_end; a['dt_window'] = dtw
            a['boundaries'] = ('v_x = 0 at x = 0 (odd symmetry) and x = Lx; dv_x/dz = 0 at z = 0 (even symmetry); '
                               'v_x = 0 at z = Lz')
            a['validity'] = 'no wave reflected from x = Lx or z = Lz enters the stored window before t_end'
            a['solver'] = f'centred differences of order {order} in space, leapfrog in time; ' + CODE_VERSION
            a['backend'] = backend_used
            a['created'] = datetime.datetime.now().isoformat(timespec='seconds')
            g = f.create_group('window')
            split_note = ('' if i_split is None else
                          f'; beyond x = {x_w[i_split]:g} (index i_split = {i_split}) only every {stride}-th x point is '
                          f'stored (spacing {stride * dx_w:g}): *_n_inner holds x[0 .. i_split], *_n_outer holds '
                          f'x[i_split], x[i_split + {stride}], ..., x[-1]; qfp_grid_read.py restores the other points '
                          'by cubic interpolation')
            g.attrs['description'] = ('fields vx and xi_x in 0 <= x <= x_win and 0 <= z <= Lz (every 2nd grid point), '
                                      'every dt_window, stored divided by their maximum in each frame (multiply frame i '
                                      'by vx_absmax[i] or xi_x_absmax[i]); rho_prime, rho_prime_rel, bx and bz follow '
                                      'from xi_x (file attribute derived_quantities)' + split_note)
            g.attrs['i_split'] = -1 if i_split is None else i_split
            g.attrs['outer_stride'] = stride
            g.create_dataset('x', data=x_w); g.create_dataset('z', data=z_w); g.create_dataset('t', data=t_w)
            g.create_dataset('rho0', data=rho0_w)
            for k_ in NAMES:
                d_ = g.create_dataset(k_ + '_absmax', data=absmax[k_])
                d_.attrs['description'] = (f'maximum of |{k_}| over the window in each stored frame, from the '
                                           'full-precision solution on the full grid')
            parts = ({'': slice(None)} if i_split is None else
                     {'_inner': slice(0, i_split + 1), '_outer': slice(i_split, nxw, stride)})
            for k_ in ('vx', 'xi_x'):
                s_ = absmax[k_].copy(); s_[s_ == 0] = 1.0
                inv = (1.0 / s_).astype(np.float32)[:, None, None]
                for suf, sl in parts.items():
                    nxp = len(range(nxw)[sl])
                    d_ = g.create_dataset(f'{k_}_n{suf}', shape=(nt, nxp, nzw), dtype='f4',
                                          chunks=(nt, nxp, min(chunk_z, nzw)),
                                          **hdf5plugin.SZ3(absolute=bounds[k_]))
                    for k0 in range(0, nzw, chunk_z):
                        k1 = min(k0 + chunk_z, nzw)
                        d_[:, :, k0:k1] = buf[k_][:, sl, k0:k1] * inv
                    d_.attrs['description'] = (f'{k_} divided by {k_}_absmax in each frame' +
                                               ('' if not suf else f' ({suf[1:]} part in x)') +
                                               f'; SZ3 absolute error bound {bounds[k_]:g}')
            # cadence check: share of the variance of the in-memory series above the window's Nyquist frequency, summed
            # over the three points; a point where the series stays below 1e-3 of the run's maximum in the window (not yet
            # reached by the waves, round-off only) is left out
            share = np.nan
            high = np.fft.rfftfreq(len(t_d), DIAG_DT) > 0.5 / dtw
            for L, top in ((diag_vx, absmax['vx'].max()), (diag_rho, absmax['rho_prime'].max())):
                F = np.zeros(len(high))
                for c in range(L.shape[1]):
                    y = L[:, c]
                    if top > 0 and np.abs(y).max() >= 1e-3 * top:
                        F += np.abs(np.fft.rfft(y - y.mean()))**2
                if F.sum() > 0:
                    share = np.nanmax([share, F[high].sum() / F.sum()])
            a['window_cadence_aliasing'] = share
            a['window_cadence_note'] = ("share of the variance of v_x (x = 0.4) or rho' (x = 0), sampled every 0.04 at "
                                        'z = 20, 45, 70 and summed over these points, that lies above the Nyquist '
                                        'frequency of the window interval (the larger of the two); points where the '
                                        'series stays below 1e-3 of the maximum in the window are left out; NaN if no '
                                        'point qualifies')
            if share > 1e-3:
                print(f'  WARNING {os.path.basename(path)}: {share:.1e} of the variance lies above the window Nyquist '
                      f'frequency; consider a shorter window interval', flush=True)
            runtime = time.time() - t0
            a['runtime_s'] = runtime
            a['compression_s'] = runtime - t_run
        del buf
    finally:
        shutil.rmtree(tdir, ignore_errors=True)
    os.replace(tmp, path)
    return dict(file=os.path.basename(path), runtime_s=runtime, cadence_share=share,
                **{k: D[k] for k in ('Lx', 'Lz', 'dt', 'courant', 'dx', 'dz')})
