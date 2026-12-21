"""Run the QFP simulation grid and write one HDF5 file per run plus index.json.

Run:  python run_grid.py            (from any folder; paths are relative to this script)
      python run_grid.py --plan     (print the design, estimated run times and file sizes, and stop)
Runs that already have a complete file in the current format are skipped, so the script can be interrupted and
restarted; files written in an older format (FILE_FORMAT in qfp_grid_solver.py) are run again and replaced.

Batches: the runs are done batch by batch (BATCH consecutive points of the Sobol sequence, longest runs first within a
batch when N_PROCS > 1). As soon as all runs of a batch are written, they are packed into one uncompressed tar file in
OUT_DIR/batches/ and the loose run files are deleted (package_batches.py): the batch files are the dataset, on this
computer and in the archive. qfp_grid_read.py and qfp_grid_view.py read runs straight from them. OUT_DIR/index.json
lists every run with its batch; OUT_DIR/batches/batches.json every batch with its size and SHA-256 checksum.
Requires numpy, scipy, h5py and hdf5plugin (pip install numpy scipy h5py hdf5plugin); numba optional (much faster).

Design: scrambled Sobol sequence in the four parameters (log scale where LOG_SCALE says so), N_RUNS points, values
rounded to SIG_FIGS significant figures. With N_RUNS a power of 2 every parameter's range, cut into N_RUNS equal
intervals, holds exactly one run (as in a Latin hypercube), and the runs fill the 4D space more evenly than random
draws. The design is a sequence: with the same SEED, N_RUNS = 16 starts with the 8 runs of N_RUNS = 8, so the grid is
extended by doubling N_RUNS and running the script again in the same folder (existing runs are skipped).
"""
import json, math, os, shutil, sys, time, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qfp_grid_solver import (run_to_file, run_file_name, domain_for, estimated_seconds, set_threads, HAVE_NUMBA,
                             CODE_VERSION, FILE_FORMAT, grid_rule)
import package_batches as PB

# ------------------------------------------------ parameters ------------------------------------------------
N_RUNS = 32768                 # number of runs: a power of 2 (16 for the test round of 17 Dec; double it to extend the grid)
BATCH = 256                    # runs per batch file: a power of 2 dividing N_RUNS (8 for the test round, 256 for the full grid;
                               # keep it fixed for a dataset)
SEED = 20261216                # seed of the scrambled Sobol sequence (keep it fixed for one dataset)
RANGES = {'rho_ratio': (2.0, 40.0),   # density contrast rho_i/rho_e
          'p': (1.0, 10.0),           # steepness of the transverse density profile (1 = Epstein, large = step-like)
          'w_x': (0.5, 2.0),          # transverse width of the initial pulse, in w
          'w_z': (0.5, 4.0)}          # longitudinal width of the initial pulse, in w
LOG_SCALE = {'rho_ratio': True, 'p': True, 'w_x': True, 'w_z': True}   # sample in log(value)
SIG_FIGS = 3                   # rounding of the sampled values (3 since 17 Dec 2026: with 2, the design repeats
                               # parameter sets from ~30000 runs on; with 3, none up to 131072 runs)
ORDER = 4                      # order of the spatial differences (4; 2 reproduces the paper's solver)
T_END = 90.0                   # end time, w/C_Ai
DT_WINDOW = 0.5                # output interval of the 2D window for w_x, w_z >= 1 (halved with each grid refinement)
X_WIN = 30.0                   # stored window 0 <= x <= X_WIN (the full z range 0 <= z - z0 <= Lz is stored)
WINDOW_Z_STRIDE = 2            # every 2nd grid point in z in the window
OUT_DIR = os.path.expanduser('~/QFP_grid_data')   # dataset folder, outside OneDrive (test round: ../results/grid_test_f3)
TMP_DIR = None                 # full-precision frames during a run (up to ~2 GB per run); None = the system's temporary folder
N_PROCS = 8                    # runs at once (memory: see the --plan output); benchmark_solver.py finds the best pair
N_THREADS = 1                  # Numba threads per run (Mac, 17 Dec 2026: 2 x 8 for the test round, 8 x 1 for the full grid)
# -------------------------------------------------------------------------------------------------------------
KEYS = ('rho_ratio', 'p', 'w_x', 'w_z')


def round_sig(v, n=None):
    return float(f'{v:.{n or SIG_FIGS}g}')


def design():
    """The list of parameter tuples (rho_ratio, p, w_x, w_z) to run, in the order of the Sobol sequence."""
    if N_RUNS < 1 or N_RUNS & (N_RUNS - 1):
        raise ValueError(f'N_RUNS = {N_RUNS}: use a power of 2 (8, 16, 32, ...)')
    from scipy.stats import qmc
    u = qmc.Sobol(d=4, scramble=True, seed=SEED).random(N_RUNS)
    pts = []
    for row in u:
        vals = []
        for k, q in zip(KEYS, row):
            lo, hi = RANGES[k]
            v = math.exp(math.log(lo) + q * (math.log(hi) - math.log(lo))) if LOG_SCALE[k] else lo + q * (hi - lo)
            vals.append(round_sig(v))
        pts.append(tuple(vals))
    return pts


# compression of file format 3 relative to format 2 by grid refinement (n_x, n_z), from the 8 runs of the Sobol test
# round (17 Dec 2026): unrefined 9.6x, refined in z 23.4x, refined in x 27.1x; no test run was refined in both (assumed
# as refined in x)
F3_RATIO = {(1, 1): 9.6, (1, 2): 23.4, (2, 1): 27.1, (2, 2): 27.1}


def window_samples(R, p, wx, wz):
    D = domain_for(R, p, wx, wz, t_end=T_END, x_win=X_WIN)
    nref = max(D['nx'], D['nz'])
    return (round(X_WIN / D['dx']) + 1) * (D['Nz'] // WINDOW_Z_STRIDE + 1) * (round(T_END * nref / DT_WINDOW) + 1)


def estimated_size_gb(R, p, wx, wz):
    """Rough HDF5 file size in file format 3: the format-2 size (~1.8 bytes per window sample, calibrated on the test
    round of 16 Dec 2026) divided by F3_RATIO."""
    nx, nz = grid_rule(p, wx, wz)
    return 1.8 * window_samples(R, p, wx, wz) / 1e9 / F3_RATIO.get((min(nx, 2), min(nz, 2)), 9.6)


def temp_disk_gb(R, p, wx, wz):
    """Temporary files of a run: v_x and xi_x frames at full precision (float32), deleted when the run file is written."""
    return 8 * window_samples(R, p, wx, wz) / 1e9


def memory_gb(R, p, wx, wz):
    D = domain_for(R, p, wx, wz, t_end=T_END, x_win=X_WIN)
    return 8 * 7 * (D['Nx'] + 5) * (D['Nz'] + 5) / 1e9


def work(g):
    """Grid points updated over a whole run: steps 2 .. n_end, region as in QuarterSolver.bounds (pulse support
    R0 = 8 max(w_x, w_z), front margin 10)."""
    D = domain_for(*g, t_end=T_END, x_win=X_WIN)
    n = np.arange(2, round(T_END / D['dt']) + 1)
    r = 8.0 * max(g[2], g[3]) + D['cae'] * n * D['dt'] + 10.0
    jA = np.minimum(D['Nx'], np.ceil(r / D['dx']).astype(np.int64) + 2)
    kA = np.minimum(D['Nz'], np.ceil(r / D['dz']).astype(np.int64) + 2)
    return float(np.sum((jA - 1) * kA))


def batch_hours(seconds, slots):
    """Time until all runs are done with `slots` runs at once, longest first (a run starts when a slot is free)."""
    import heapq
    free = [0.0] * slots
    for s in sorted(seconds, reverse=True):
        heapq.heappush(free, heapq.heappop(free) + s)
    return max(free) / 3600


BENCHMARK_FILE = os.path.join(HERE, 'benchmark_result.json')    # written by benchmark_solver.py
OVERHEAD = (1.6, 2.0)          # real time / stepping time (file writing, overheads): Mac test round of 16 Dec 2026


def hm(h):
    return f'{h * 60:.0f} min' if h < 1 else f'{h:.1f} h'


def time_estimates(pts):
    """Single-core time (estimated_seconds) and, if benchmark_solver.py has measured this computer, the wall-clock
    time of the stepping with N_PROCS x N_THREADS (and with 1 x 1) by its model. Returns a list of lines."""
    single = sum(estimated_seconds(*g, order=ORDER, t_end=T_END) for g in pts) / 3600
    lines = [f'  single-core time, rough upper bound (whole grid updated at every step; calibration of 14-16 Dec 2026): '
             f'{hm(single)}']
    if not os.path.exists(BENCHMARK_FILE):
        return lines + ['  wall-clock time with N_PROCS x N_THREADS: run benchmark_solver.py once on this computer']
    B = json.load(open(BENCHMARK_FILE))
    ms = {tuple(int(v) for v in k.split('x')): t for k, t in B['ms_per_step'].items()}
    W = [work(g) for g in pts]
    out = []
    for (npr, th), label in (((1, 1), 'one run at a time, 1 thread'),
                             ((N_PROCS, N_THREADS), f'N_PROCS = {N_PROCS}, N_THREADS = {N_THREADS}')):
        if (npr, th) not in ms:
            out.append(f'    {label}: not measured by benchmark_solver.py')
            continue
        h = batch_hours([w * ms[(npr, th)] / B['test_grid_points'] / 1e3 for w in W], npr)
        out.append(f'    {label}: {hm(h)} of stepping, {hm(OVERHEAD[0] * h)} to {hm(OVERHEAD[1] * h)} with file '
                   'writing and overheads')
    return lines + [f'  wall-clock time (benchmark_solver.py on {B.get("computer", "this computer")}, '
                    f'{B.get("date", "")}):'] + out


def plan_table(pts):
    if len(pts) > 64:
        return plan_summary(pts)
    rows, tot_s, tot_gb, max_s = [], 0.0, 0.0, 0.0
    for g in pts:
        R, p, wx, wz = g
        D = domain_for(R, p, wx, wz, t_end=T_END, x_win=X_WIN)
        s, gb = estimated_seconds(R, p, wx, wz, order=ORDER, t_end=T_END), estimated_size_gb(R, p, wx, wz)
        tot_s += s; tot_gb += gb; max_s = max(max_s, s)
        rows.append(f'  {R:6g} {p:5g} {wx:5g} {wz:5g}   {D["nx"]}x{D["nz"]}  {D["Nx"]:5d} x {D["Nz"]:5d}  dt={D["dt"]:<7g}'
                    f' {s / 60:6.1f} min  {gb * 1e3:6.1f} MB  {memory_gb(R, p, wx, wz):4.1f} GB  {temp_disk_gb(R, p, wx, wz):4.1f} GB')
    head = ('  rho_i/rho_e   p   w_x   w_z  refine   grid (x, z)      time step   est. time    file    memory  temp. files')
    return '\n'.join([head] + rows + [f'  total: {len(pts)} runs, {tot_gb:.2f} GB in file format 3 (est. time: '
                                       f'single core, fourth-order scheme, {"Numba" if HAVE_NUMBA else "NumPy"})']
                     + time_estimates(pts))


def plan_summary(pts):
    s = np.array([estimated_seconds(*g, order=ORDER, t_end=T_END) for g in pts])
    gb = np.array([estimated_size_gb(*g) for g in pts])
    mem = max(memory_gb(*g) for g in pts); tmp = max(temp_disk_gb(*g) for g in pts)
    nb = len(pts) // BATCH
    bs = gb.reshape(nb, BATCH).sum(axis=1) if nb else gb
    return '\n'.join([f'  {len(pts)} runs in {nb} batches of {BATCH}', f'  files: {gb.sum():.0f} GB in file format 3 '
                      f'(largest run {gb.max() * 1e3:.0f} MB), batch files {bs.min():.2f}-{bs.max():.2f} GB',
                      f'  per run at most {mem:.1f} GB of memory and {tmp:.1f} GB of temporary files (TMP_DIR); free disk '
                      f'space needed: ~{gb.sum() + N_PROCS * tmp + bs.max():.0f} GB'] + time_estimates(pts))


def one_run(args):
    R, p, wx, wz = args
    set_threads(N_THREADS)
    path = os.path.join(OUT_DIR, 'runs', run_file_name(R, p, wx, wz))
    print(f'start {os.path.basename(path)}  (estimated {estimated_seconds(R, p, wx, wz, order=ORDER, t_end=T_END) / 60:.1f} min)',
          flush=True)
    res = run_to_file(path, R, p, wx, wz, t_end=T_END, dt_window=DT_WINDOW, x_win=X_WIN,
                      window_z_stride=WINDOW_Z_STRIDE, order=ORDER, tmp_dir=TMP_DIR,
                      verbose=N_RUNS <= 64)                  # t = 10, 20, ... lines only for small test rounds
    print(f'done  {res["file"]}  ({res["runtime_s"]:.0f} s)', flush=True)
    return res


def up_to_date(path):
    """True if the run file exists and was written in the current file format."""
    if not os.path.exists(path):
        return False
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            return str(f.attrs.get('file_format', '')) == FILE_FORMAT
    except OSError:
        return False


def run_entry(path, file):
    """Index entry of a run file (parameters and set-up from its attributes)."""
    import h5py
    with h5py.File(path, 'r') as f:
        a = f.attrs
        r = dict(file=file, rho_ratio=float(a['rho_ratio']), p=float(a['p']), w_x=float(a['w_x']),
                 w_z=float(a['w_z']), Lx=float(a['Lx']), Lz=float(a['Lz']), dx=float(a['dx']), dz=float(a['dz']),
                 dt=float(a['dt']), dt_window=float(a['dt_window']), order=int(a['order']), t_end=float(a['t_end']),
                 refinement_x=int(a['refinement_x']), refinement_z=int(a['refinement_z']),
                 runtime_s=round(float(a['runtime_s']), 1), created=str(a['created']), bytes=os.path.getsize(path),
                 file_format=str(a.get('file_format', '')))
        if 'window_cadence_aliasing' in a:                     # NaN (not computed) -> null: JSON has no NaN
            v = float(a['window_cadence_aliasing'])
            r['window_cadence_aliasing'] = None if math.isnan(v) else v
    return r


def write_index(pts):
    """Rebuild index.json from the packed batches (batches/batches.json) and the loose run files in runs/."""
    sobol = {'runs/' + run_file_name(*g): i for i, g in enumerate(pts)}
    runs, packed = [], set()
    for m in PB.load_manifest(OUT_DIR)['batches']:
        for e in m['runs']:
            runs.append(dict(e, batch=m['file'])); packed.add(e['file'])
    rdir = os.path.join(OUT_DIR, 'runs')
    for fn in sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []:
        if fn.endswith('.h5') and 'runs/' + fn not in packed:
            runs.append(dict(run_entry(os.path.join(rdir, fn), 'runs/' + fn), batch=None))
    for r in runs:
        r['sobol_index'] = r['grid_number'] = sobol.get(r['file'])           # the same number, two names
    runs.sort(key=lambda r: tuple(r[k] for k in KEYS))
    index = dict(
        dataset='QFP simulation grid (Sobol design)',
        description=('Impulsively generated fast sausage wave trains in a zero-beta plasma slab; one HDF5 file per run, '
                     'packed in batch files of consecutive Sobol points (batches/*.tar)'),
        reference='Kolotkov, Luxton & Shepherd, Dispersive widening of fast magnetoacoustic wave trains in the solar corona (MNRAS)',
        code_version=CODE_VERSION, file_format=FILE_FORMAT, batch_size=BATCH,
        updated=datetime.datetime.now().isoformat(timespec='seconds'),
        parameters={'rho_ratio': 'density contrast rho_i/rho_e', 'p': 'profile steepness',
                    'w_x': 'pulse transverse width (w)', 'w_z': 'pulse longitudinal width (w)'},
        design=dict(method='scrambled Sobol sequence (scipy.stats.qmc.Sobol)', n_runs=len(pts), seed=SEED,
                    ranges=RANGES, log_scale=LOG_SCALE, significant_figures=SIG_FIGS,
                    points=[dict(zip(KEYS, g)) for g in pts]),
        runs=runs)
    with open(os.path.join(OUT_DIR, 'index.json') + '.part', 'w') as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.join(OUT_DIR, 'index.json') + '.part', os.path.join(OUT_DIR, 'index.json'))
    return index


def batch_done(man, b):
    """True if batch b is packed in the current file format with this BATCH."""
    m = next((x for x in man['batches'] if x['batch'] == b), None)
    return (m is not None and m.get('file_format') == FILE_FORMAT and len(m['runs']) == BATCH
            and os.path.exists(os.path.join(OUT_DIR, 'batches', m['file'])))


def runs_to_do(pts):
    """Design points not yet done: not in a batch packed in the current format, and no loose run file in it."""
    man = PB.load_manifest(OUT_DIR) if os.path.isdir(OUT_DIR) else dict(batches=[])
    done = {b for b in range(len(pts) // BATCH) if batch_done(man, b)}
    return [g for i, g in enumerate(pts) if i // BATCH not in done
            and not up_to_date(os.path.join(OUT_DIR, 'runs', run_file_name(*g)))]


def pack_if_complete(pts, b):
    """Pack batch b when all its runs are written in the current format; returns True if packed."""
    files = ['runs/' + run_file_name(*g) for g in pts[b * BATCH:(b + 1) * BATCH]]
    if not all(up_to_date(os.path.join(OUT_DIR, f)) for f in files):
        return False
    m = PB.pack_batch(OUT_DIR, b, BATCH, [run_entry(os.path.join(OUT_DIR, f), f) for f in files], FILE_FORMAT)
    print(f'packed batch {b}: {m["file"]} ({m["bytes"] / 1e9:.2f} GB); loose run files removed', flush=True)
    return True


def main():
    pts = design()
    if BATCH < 1 or BATCH & (BATCH - 1) or N_RUNS % BATCH:
        raise ValueError(f'BATCH = {BATCH}: use a power of 2 that divides N_RUNS = {N_RUNS}')
    print(f'Sobol design, {len(pts)} runs (seed {SEED}) in batches of {BATCH}; solver: '
          f'{"Numba" if HAVE_NUMBA else "NumPy (pip install numba: ~5-20x faster)"}, '
          f'{N_PROCS} run(s) at once, {N_THREADS} thread(s) each:')
    print(plan_table(pts), flush=True)
    if '--plan' in sys.argv:
        return
    os.makedirs(os.path.join(OUT_DIR, 'runs'), exist_ok=True)
    PB.copy_extra(HERE, OUT_DIR)                                     # travel with the dataset and inside every batch
    man = PB.load_manifest(OUT_DIR)
    if man.get('batch_size', BATCH) != BATCH:
        raise ValueError(f'{OUT_DIR} was packed in batches of {man["batch_size"]}: keep BATCH = {man["batch_size"]}')
    nb = N_RUNS // BATCH
    open_batches = [b for b in range(nb) if not batch_done(man, b)]
    for b in list(open_batches):                                    # batches already complete as loose files
        if pack_if_complete(pts, b):
            open_batches.remove(b)
    todo = [(b, g) for b in open_batches for g in pts[b * BATCH:(b + 1) * BATCH]
            if not up_to_date(os.path.join(OUT_DIR, 'runs', run_file_name(*g)))]
    # batch by batch; within a batch: one at a time cheapest first (results appear early), several at once longest
    # first (no long run starts last and keeps the batch waiting)
    todo.sort(key=lambda bg: (bg[0], (-1 if N_PROCS > 1 else 1) * estimated_seconds(*bg[1], order=ORDER, t_end=T_END)))
    left = {b: sum(1 for bb, _ in todo if bb == b) for b in open_batches}
    print(f'{nb - len(open_batches)} of {nb} batches done, {len(todo)} runs to do; output: {os.path.abspath(OUT_DIR)}',
          flush=True)
    t0 = time.time()

    sobol = {g: i for i, g in enumerate(pts)}
    n_done, n_todo, b_done, b_todo = 0, len(todo), 0, len(left)

    def finished(g):
        # index.json is rewritten when a batch is packed (it lists all runs: rewriting it after every run of a large
        # grid would cost more than the runs), and progress is reported then
        nonlocal n_done, b_done
        n_done += 1
        b = sobol[g] // BATCH
        left[b] -= 1
        if left[b] == 0 and pack_if_complete(pts, b):
            b_done += 1
            write_index(pts)
            el = time.time() - t0
            print(f'progress: {b_done} of {b_todo} batches ({n_done} of {n_todo} runs) in {hm(el / 3600)}; about '
                  f'{hm(el / b_done * (b_todo - b_done) / 3600)} to go '
                  f'({datetime.datetime.now():%a %d %b %H:%M})', flush=True)

    if N_PROCS > 1 and len(todo) > 1:
        from multiprocessing import Pool
        with Pool(N_PROCS) as pool:
            for res, g in pool.imap_unordered(one_run_g, [g for _, g in todo]):
                finished(g)
    else:
        for _, g in todo:
            one_run(g)
            finished(g)
    index = write_index(pts)
    n_packed = sum(1 for r in index['runs'] if r.get('batch'))
    print(f'finished in {time.time() - t0:.0f} s; {len(index["runs"])} runs listed in index.json, {n_packed} of them in '
          f'batch files')


def one_run_g(g):
    return one_run(g), g


if __name__ == '__main__':
    main()
