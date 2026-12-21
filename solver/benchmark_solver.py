"""Benchmark of the grid solver on this computer, and the best N_PROCS and N_THREADS for run_grid.py.

Run:  python benchmark_solver.py   (Anaconda Python with numpy, scipy and numba, e.g. the run button in VS Code;
      a few minutes; prints tables and a recommendation; close other heavy programs while it runs)
Writes benchmark_result.json next to this script (the measured time per step for every setting), from which
run_grid.py --plan estimates the wall-clock time of its runs for its N_PROCS and N_THREADS.
Test grid: the largest grid among the runs of run_grid.py still to do (in the 8-run test round rho_i/rho_e = 31,
p = 4.1, w_x = 0.86, w_z = 1.5: 2732 x 2809 points), with the whole grid updated at every step, so every step costs
the same.
1. NumPy and Numba give the same field (50 steps).
2. One run: time per step with NumPy, and with Numba on 1, 2, 4, ... threads.
3. Several runs at once (as with N_PROCS in run_grid.py), each with its own grid: all of them wait at a common start
   and then step together, so that they compete for the memory bandwidth as in a real batch.
4. Estimated time of the runs of run_grid.py still to do, one run at a time on one thread (single core) and for every
   setting measured: the work of a run counts the
   grid points actually updated at each step (the region reached by the waves, as in QuarterSolver.bounds), the runs
   start longest first (as run_grid.py does with N_PROCS > 1), and every run steps at the speed measured for that
   setting with all slots busy. File writing is not included. The minutes are approximate: in a
   real run the cost per grid point changes as the active region grows (lower while it fits in the cache, higher
   once it spans all rows but only part of each row), and per-step overheads and file writing weigh more in small
   runs. The 8-run test round on Dmitrii's Mac (16 Dec 2026, 2 x 8) took 55 s against an estimate of 0.5 min:
   1.6-1.7x the estimate for the two largest runs and 2.4-2.9x for the small ones. The comparison between settings
   is more reliable than the minutes themselves.
Recommendation: the setting that finishes the runs of run_grid.py soonest, and the setting with the largest total
throughput, which is the better choice for a large grid of many runs.
"""
import json, os, platform, sys, time, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qfp_grid_solver as Q
import run_grid as G                    # design, T_END, X_WIN, ORDER and OUT_DIR of the runs to be done

# ------------------------------------------------ parameters ------------------------------------------------
STEPS = 200                             # timed steps per Numba measurement
STEPS_NUMPY = 20                        # timed steps for the NumPy measurement (about 10-20x slower)
THREADS = (1, 2, 4, 6, 8, 12, 16)       # threads for one run on its own (up to the cores available)
PARALLEL = ((2, 1), (4, 1), (6, 1), (8, 1), (12, 1), (16, 1), (2, 2), (4, 2), (6, 2), (8, 2),
            (2, 4), (4, 4), (2, 8))     # (runs at once, threads each); pairs needing more cores are skipped
MEMORY_SHARE = 0.7                      # skip pairs whose grids would need more than this share of the memory
# -------------------------------------------------------------------------------------------------------------

_START = None                           # barrier shared by the runs of one measurement (set in every process)


def domain(g):
    R, p, wx, wz = g
    return Q.domain_for(R, p, wx, wz, t_end=G.T_END, x_win=G.X_WIN)


def make(g, backend):
    R, p, wx, wz = g
    D = domain(g)
    return Q.QuarterSolver(R, p, wx, wz, D['Nx'], D['Nz'], dx=D['dx'], dz=D['dz'], dt=D['dt'], order=G.ORDER,
                           active=False, density=True, backend=backend)


def ms_per_step(S, n):
    t0 = time.perf_counter()
    for _ in range(n):
        S.step()
    return (time.perf_counter() - t0) / n * 1e3


def _init(barrier):
    global _START
    _START = barrier


def worker(args):
    threads, g = args
    Q.set_threads(threads)
    S = make(g, 'numba')
    S.step(); S.step()                  # warm-up (loads the compiled kernel)
    _START.wait(timeout=900)            # every run starts the timing at the same moment
    return ms_per_step(S, STEPS)


def main():
    if not Q.HAVE_NUMBA:
        sys.exit('Numba is not installed (conda install numba)')
    ncpu, nthr = os.cpu_count(), Q._nb.config.NUMBA_NUM_THREADS
    mem = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9
    pts = G.design()
    todo = G.runs_to_do(pts)
    which = f'{len(todo)} runs of run_grid.py still to do' if todo else f'all {len(pts)} runs of run_grid.py (all done)'
    todo = todo or pts
    case = max(todo, key=lambda g: domain(g)['Nx'] * domain(g)['Nz'])
    D = domain(case)
    npts = (D['Nx'] - 1) * D['Nz']                                  # points updated per step (rows 1 .. Nx-1)
    mem_run = G.memory_gb(*case)
    print(f'{which}; test grid: the largest, rho_i/rho_e = {case[0]:g}, p = {case[1]:g}, w_x = {case[2]:g}, '
          f'w_z = {case[3]:g}: {D["Nx"]} x {D["Nz"]} = {npts / 1e6:.1f} M points, order {G.ORDER}')
    print(f'{ncpu} cores, {mem:.0f} GB memory; Numba {Q._nb.__version__}, up to {nthr} threads')

    S0, S1 = make(case, 'numpy'), make(case, 'numba')
    for _ in range(50):
        S0.step(); S1.step()
    d = np.abs(S0.field('v') - S1.field('v')).max() / np.abs(S0.field('v')).max()
    print(f'1. NumPy vs Numba after 50 steps: max |difference| / max |v| = {d:.1e}')

    t_np = ms_per_step(S0, STEPS_NUMPY)
    del S0
    print(f'2. one run: NumPy {t_np:8.1f} ms per step')
    speed = {}                                                      # (runs at once, threads) -> ms per step per run
    for th in THREADS:
        if th > min(ncpu, nthr):
            continue
        Q.set_threads(th)
        S1.step(); S1.step()
        speed[(1, th)] = t = ms_per_step(S1, STEPS)
        print(f'   one run: Numba, {th:2d} thread(s) {t:8.2f} ms per step  ({t_np / t:5.1f}x NumPy)')
    del S1
    t1, th1 = min((t, k[1]) for k, t in speed.items())

    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    print('3. several runs at once, each with its own grid of the same size, started together:')
    for nproc, th in PARALLEL:
        if nproc * th > ncpu or th > nthr:
            continue
        if nproc * mem_run > MEMORY_SHARE * mem:
            print(f'   {nproc:2d} runs x {th} thread(s): skipped (about {nproc * mem_run:.0f} GB of memory)')
            continue
        with ctx.Pool(nproc, initializer=_init, initargs=(ctx.Barrier(nproc),)) as pool:
            t = float(np.mean(pool.map(worker, [(th, case)] * nproc, chunksize=1)))
        speed[(nproc, th)] = t
        print(f'   {nproc:2d} runs x {th} thread(s): {t:8.2f} ms per step each, together {nproc / t * 1e3:6.0f} '
              f'steps/s ({nproc / t * t1:4.1f}x one run with {th1} threads)')

    json.dump(dict(date=datetime.date.today().isoformat(), computer=f'{platform.node()} ({platform.machine()}, {ncpu} cores)',
                   test_grid=dict(zip(('rho_ratio', 'p', 'w_x', 'w_z'), case)), test_grid_points=npts, order=G.ORDER,
                   numpy_ms_per_step=t_np, ms_per_step={f'{k[0]}x{k[1]}': v for k, v in speed.items()}),
              open(G.BENCHMARK_FILE, 'w'), indent=1)
    W = [G.work(g) for g in todo]
    lo, hi = G.OVERHEAD
    print(f'4. estimated time of the {len(todo)} runs (stepping only, longest first, {sum(W) / 1e9:.0f} billion point '
          f'updates in all; with file writing and overheads real runs take about {lo}-{hi}x longer, Mac test round of '
          f'16 Dec 2026):')
    single = G.batch_hours([w * speed[(1, 1)] / npts / 1e3 for w in W], 1) * 60
    print(f'   single core (one run at a time, 1 thread): {single:8.1f} min  ({G.hm(lo * single / 60)} to '
          f'{G.hm(hi * single / 60)} with file writing)')
    est = {}
    for (nproc, th), t in speed.items():
        if nproc <= len(todo):
            est[(nproc, th)] = G.batch_hours([w * t / npts / 1e3 for w in W], nproc) * 60
    for (nproc, th), m in sorted(est.items(), key=lambda kv: kv[1]):
        print(f'   N_PROCS = {nproc:2d}, N_THREADS = {th:2d}: {m:8.1f} min  ({single / m:4.1f}x single core; '
              f'{G.hm(lo * m / 60)} to {G.hm(hi * m / 60)} with file writing)')

    bp, bt = min(est, key=est.get)
    tp, tt = max(speed, key=lambda k: k[0] / speed[k])
    print('Recommendation for run_grid.py:')
    print(f'   the {len(todo)} runs to do: N_PROCS = {bp}, N_THREADS = {bt} (estimated {est[(bp, bt)]:.1f} min of stepping)')
    near = [k for k in sorted(est, key=est.get) if k != (bp, bt) and est[k] <= 1.1 * est[(bp, bt)]]
    if near:
        print('      within 10% (as good within the timing noise): '
              + '; '.join(f'N_PROCS = {k[0]}, N_THREADS = {k[1]}' for k in near))
    print(f'   a large grid of many runs: N_PROCS = {tp}, N_THREADS = {tt} (largest throughput, '
          f'{tp / speed[(tp, tt)] * 1e3:.0f} steps/s on this grid)')
    print(f'   one run on its own: {th1} thread(s)')
    print(f'Measured speeds written to {os.path.basename(G.BENCHMARK_FILE)}; run_grid.py --plan now estimates the '
          f'wall-clock time for its N_PROCS and N_THREADS.')


if __name__ == '__main__':
    main()
