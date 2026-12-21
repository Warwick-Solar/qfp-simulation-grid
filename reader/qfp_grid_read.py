"""Read a run of the QFP simulation grid and compute the derived fields (file formats 2 and 3).

Each run file stores, in the group `window`, the transverse velocity v_x and the transverse displacement
xi_x = int v_x dt on 0 <= x <= x_win, 0 <= z - z0 <= Lz, every dt_window. In the zero-beta model (field along z,
v_z = 0) everything else follows from xi_x (Kupriyanova et al. 2022, Radiophys. Quantum Electron. 65, 263, eqs. 3-5):
    rho_prime     = rho'/rho_e = -d(rho0 xi_x)/dx    density perturbation over the external density (rho0 in units of rho_e)
    rho_total     = rho/rho_e = rho0 + a rho'    total density, for pictures: the runs are linear and their amplitude
                    is arbitrary, so rho' is scaled in each frame (a) to make its largest value on the axis
                    TOTAL_AXIS_AMPLITUDE (10 %) of rho0
    bx            = B_x/B0 =  d xi_x/dz       transverse magnetic field perturbation
    bz            = B_z/B0 = -d xi_x/dx       longitudinal magnetic field perturbation
Derivatives: fourth-order centred differences on the stored grid; ghost points from the symmetries (xi_x odd in x about
x = 0, even in z about z = 0); fourth-order one-sided differences at the last two points in x and z. The viewer
(qfp_grid_view.py) uses these functions.

File format 3 (17 Dec 2026, the dataset's format): each frame of v_x and xi_x is stored divided by its maximum
(window/vx_absmax, window/xi_x_absmax) and compressed with SZ3 with an error bound relative to that maximum: 3e-3 for
v_x, 1e-4 for xi_x (file attributes sz3_bound_vx, sz3_bound_xi_x). In runs refined in x the window beyond x ~ 2 w is
stored at the base spacing 0.2 w (datasets *_n_inner and *_n_outer) and field() restores the full grid by cubic
interpolation. Worst errors per frame in a test of 8 runs (17 Dec 2026, t >= 20, relative to each frame's maximum):
v_x 0.1 % rms, 0.5 % at the worst point; rho'/rho0 0.02 % rms, 1 % at the worst point; B_x 0.02 % / 0.2 %;
B_z 0.06 % / 2 % (the largest values in the run with the steepest profile, p = 9.2). Each chunk holds all frames, so
field() decompresses the whole field at every call (about a second for the largest runs): read all the frames you need
in one call. Peaks narrower than the stored z spacing can fall between stored points: the *_absmax datasets, computed on
the full grid, can then exceed the maximum of the stored or derived field by a few per cent.
File format 2 (16 Dec 2026): v_x and xi_x as float32 with 12-bit mantissas, gzip; read the same way.

Batches: the dataset is distributed as uncompressed tar files of consecutive Sobol points (runs/*.h5 plus
index_batchNNN.json). A run is read straight from its batch without unpacking: load('qfp_grid_batch003_...tar',
'runs/rho12_p6.8_wx1.8_wz0.69.h5') (or only the file name); dataset_runs(folder) lists the runs of a dataset folder or a
batch file with everything needed to load them. Unpacked batches (tar -xf) are plain run files, read with load(path).
load(batch, n) reads run number n (0 to 255) of a batch file or of the folder of an unpacked batch; load(folder, n)
reads, from a folder of batches, the run whose number in the whole grid is n (as in the batch file names, 0 to 32767).

Usage:
    import qfp_grid_read as qr
    run = qr.load('qfp_grid_batch003_runs00768-01023.tar', 17, verbose=True)   # run 17 of the batch; prints a summary
    run = qr.load('runs/rho31_p4.1_wx0.86_wz1.5.h5')               # or a run file: coordinates, rho0, attributes
    rho = qr.field(run, 'rho_prime', frames=slice(100, 110))     # (frames, x, z), float32
    full = qr.mirror_sausage(rho, 'rho_prime')                   # adds x < 0 by the sausage symmetry: x = run['x_full']
    for e in qr.dataset_runs('qfp_grid_batch000_runs00000-00255.tar'):
        run = qr.load(e['path'], e['member'])                    # e also holds rho_ratio, p, w_x, w_z, ...
Viewer: python qfp_grid_view.py <batch file or dataset folder> (opens the viewer in the browser).
Requires numpy, h5py and, for format 3, hdf5plugin (pip install hdf5plugin).
"""
import io, os, sys, json, glob, tarfile
import numpy as np

FIELDS = ('vx', 'xi_x', 'rho_prime', 'rho_total', 'bx', 'bz')
ODD_IN_X = {'vx': True, 'xi_x': True, 'rho_prime': False, 'rho_total': False, 'bx': True, 'bz': False}
DESCRIPTION = {'vx': 'transverse velocity v_x', 'xi_x': 'transverse displacement xi_x',
               'rho_prime': "density perturbation over the external density, rho'/rho_e",
               'rho_total': "total density rho/rho_e = rho0 + rho', rho' scaled to TOTAL_AXIS_AMPLITUDE of rho0 on the axis",
               'bx': 'transverse magnetic field perturbation B_x/B0', 'bz': 'longitudinal magnetic field perturbation B_z/B0'}
TOTAL_AXIS_AMPLITUDE = 0.10    # rho_total: largest |rho'/rho0| on the axis (x = 0) in each frame
BATCH = 16                     # frames per batch when computing derived fields (memory)


def _h5():
    import h5py
    try:
        import hdf5plugin      # noqa: F401  registers the SZ3 filter with h5py
    except ImportError:
        pass                   # format 2 files need no plugin; format 3 files then fail with a message from field()
    return h5py


_TAR = {}                      # tar path -> (mtime, {member name: (offset, size)})


def tar_members(path):
    """{member name: (byte offset, size)} of the regular files in an (uncompressed) tar file."""
    key = os.path.abspath(path)
    mt = os.path.getmtime(key)
    if key not in _TAR or _TAR[key][0] != mt:
        with tarfile.open(key, 'r:') as t:
            _TAR[key] = (mt, {m.name: (m.offset_data, m.size) for m in t.getmembers() if m.isfile()})
    return _TAR[key][1]


class _Member(io.RawIOBase):
    """Read-only file object for the bytes offset .. offset + size of a file (a member of an uncompressed tar)."""
    def __init__(self, path, offset, size):
        self._f = open(path, 'rb'); self._off = offset; self._size = size; self._pos = 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self._pos
    def seek(self, pos, whence=0):
        self._pos = pos if whence == 0 else self._pos + pos if whence == 1 else self._size + pos
        return self._pos
    def readinto(self, b):
        n = max(0, min(len(b), self._size - self._pos))
        if n == 0:
            return 0
        self._f.seek(self._off + self._pos)
        got = self._f.readinto(memoryview(b)[:n])
        self._pos += got
        return got
    def close(self):
        self._f.close(); super().close()


def _open(run):
    h5py = _h5()
    if run.get('member') is None:
        return h5py.File(run['path'], 'r')
    off, size = run['member_span']
    return h5py.File(_Member(run['path'], off, size), 'r')


def load(path, member=None, verbose=False):
    """Coordinates, background density and attributes of a run (no field data): a run file; or, of a batch file or the
    folder of an unpacked batch, the run number `member` (0 to 255) or the run `member` by name (its path in the tar,
    e.g. 'runs/rho12_p6.8_wx1.8_wz0.69.h5', or only the file name); or, from a folder of batches, the run whose number
    in the whole grid is `member` (as in the batch file names, 0 to 32767), whichever batches the folder holds.
    run['number'] is the run's number in its batch and run['grid_number'] its number in the whole grid (from the batch
    index, or from the run file's attributes grid_number, batch_number and number_in_batch, so that a run file taken
    out of its batch also knows them).
    verbose=True prints a short summary of the run (describe(run)): parameters, grid, array sizes, fields, units;
    print(describe(run, full=True)) gives also the solver grid and the storage."""
    number = in_batch = in_grid = None
    if isinstance(member, (int, np.integer)) and not isinstance(member, bool):
        number = int(member)
        order = lambda r: (r.get('sobol_index') is None, r.get('sobol_index') or 0, r['file'])  # unnumbered runs last
        source = os.path.normpath(path)
        runs = sorted(dataset_runs(source), key=order)
        if source.endswith('.tar') or glob.glob(os.path.join(source, 'index_batch*.json')):   # one batch: n = 0 to 255
            if not 0 <= number < len(runs):
                raise IndexError(f'run number {number}: there are {len(runs)} runs (0 to {len(runs) - 1}) in {_short(path)}')
            e = runs[number]
        else:                                                    # a folder of batches: n = the run's number in the grid
            e = next((r for r in runs if r.get('sobol_index') == number), None)
            if e is None:
                raise IndexError(f'run {number} of the grid is not in {_short(path)}; it holds runs {_ranges(runs)}')
        batch_of = lambda r: r.get('batch') or os.path.dirname(os.path.dirname(os.path.abspath(r['path'])))
        in_batch = runs.index(e) - next(i for i, r in enumerate(runs) if batch_of(r) == batch_of(e))  # runs in order
        in_grid = e.get('sobol_index')
        path, member = e['path'], e['member']
    run = dict(path=path, member=None, number=in_batch, grid_number=in_grid, batch_number=None,
               in_batch_folder=number is not None and member is None)          # an unpacked run found by its number
    if member is not None or str(path).endswith('.tar'):
        if member is None:
            raise ValueError(f'{_short(path)} is a batch file: give the run number, e.g. load(path, 0)')
        mem = tar_members(path)
        name = member if member in mem else next((m for m in mem if os.path.basename(m) == os.path.basename(member)), None)
        if name is None:
            raise KeyError(f'{member} is not in {_short(path)}')
        run.update(member=name, member_span=mem[name])
    with _open(run) as f:
        g = f['window']
        if 'vx_n' in g or 'vx_n_inner' in g:
            fmt = 3
        elif 'xi_x' in g:
            fmt = 2
        else:
            raise ValueError(f'{_short(path)}: no xi_x dataset (file format 1); re-run it with run_grid.py')
        run.update(format=fmt, attrs={k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()},
                   x=g['x'][:], z=g['z'][:], t=g['t'][:], rho0=g['rho0'][:],
                   absmax={k[:-7]: g[k][:] for k in g if k.endswith('_absmax')},
                   i_split=int(g.attrs.get('i_split', -1)), outer_stride=int(g.attrs.get('outer_stride', 1)))
    A = run['attrs']
    if 'grid_number' in A:                                   # the run's numbers, in its attributes since 21 Dec 2026
        run['grid_number'] = int(A['grid_number']) if run['grid_number'] is None else run['grid_number']
        run['number'] = int(A['number_in_batch']) if run['number'] is None else run['number']
        run['batch_number'] = int(A['batch_number'])
    run['x_full'] = np.concatenate([-run['x'][:0:-1], run['x']])
    if verbose:
        print('\n' + describe(run) + '\n')                  # with an empty line before and after it
    return run


def _short(path):
    """`path` for messages: relative to the current folder if that is short (at most two '..'), else from ~."""
    full = os.path.normpath(os.path.abspath(path))
    home = os.path.expanduser('~')
    short = '~' + full[len(home):] if full == home or full.startswith(home + os.sep) else full
    try:
        rel = os.path.relpath(full)
    except ValueError:                                           # another drive (Windows)
        return short
    return rel if rel.split(os.sep).count('..') <= 2 and len(rel) < len(short) else short


def _ranges(runs):
    """The grid numbers of `runs` as text, e.g. '768-1023, 1792-2047'."""
    n = sorted(r['sobol_index'] for r in runs if r.get('sobol_index') is not None)
    if not n:
        return 'none with a grid number (load them by file name)'
    cuts = [0] + [i for i in range(1, len(n)) if n[i] != n[i - 1] + 1] + [len(n)]
    return ', '.join(f'{n[a]}' if n[a] == n[b - 1] else f'{n[a]}-{n[b - 1]}' for a, b in zip(cuts, cuts[1:]))


def _disk_bytes(run):
    return run['member_span'][1] if run.get('member') else os.path.getsize(run['path'])


def describe(run, full=False):
    """A text summary of a run loaded with load(): file, parameters, grid, fields, size and units; full=True adds the
    stored half-space, the solver grid and the storage."""
    import textwrap
    A, x, z, t = run['attrs'], run['x'], run['z'], run['t']
    g = lambda k, d=float('nan'): A.get(k, d)
    nt, nx, nz = len(t), len(x), len(z)
    W = 14                                                   # width of the labels

    def row(label, text):
        return textwrap.fill(text, width=100, initial_indent=f'  {label:<{W}}', subsequent_indent=' ' * (W + 2))

    def axis(name, a, unit, n, what):
        rng = f'0 to {a[-1]:.4g} {unit}'
        return row(name, f'{rng:<18}d{name[0]} = {f"{a[1] - a[0]:.3g} {unit}":<14}({n} {what})')

    lines = [row('file', os.path.basename(run['member'] or run['path']))]
    if run['member']:
        lines.append(row('batch file', os.path.basename(run['path'])))
    elif run.get('in_batch_folder'):
        lines.append(row('batch folder', os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(run['path']))))))
    if run.get('number') is not None:
        ng, nb = run.get('grid_number'), run.get('batch_number')
        where = 'this batch' if run['member'] or run.get('in_batch_folder') or nb is None else f'batch {nb}'
        lines.append(row('run', f"{run['number']} of {where}" + (f', {ng} of the whole grid' if ng is not None else '')))
    lines += [row('parameters', f"rho_i/rho_e = {g('rho_ratio'):g},   p = {g('p'):g},   w_x = {g('w_x'):g} w,   "
                                f"w_z = {g('w_z'):g} w"),
              row('C_Ae', f"{g('C_Ae'):.3g} C_Ai  (external Alfven speed)"),
              axis('x', x, 'w', nx, 'points'),
              axis('z - z0', z, 'w', nz, 'points'),
              axis('t', t, 'w/C_Ai', nt, 'frames'),
              row('fields', "stored    vx = v_x,  xi_x = xi_x (displacement)"),
              row('', "derived   rho_prime = rho'/rho_e,"),
              row('', f"          rho_total = rho/rho_e = rho_0 + rho' with rho' = {TOTAL_AXIS_AMPLITUDE:.0%} of rho_0 "
                      f"on the axis,"),
              row('', "          bx = B_x/B_0,  bz = B_z/B_0   (from xi_x)"),
              row('size', f'{_disk_bytes(run) / 1e6:.1f} MB on disk;   {nt * nx * nz * 4 / 1e9:.2f} GB of RAM per field once read '
                          f'(float32)'),
              row('units', 'lengths in w, speeds in C_Ai, times in w/C_Ai, density in rho_e; amplitude arbitrary')]
    if full:
        if run['format'] == 3:
            store = (f"file format 3: each frame divided by its maximum and compressed with SZ3, error bounds "
                     f"{g('sz3_bound_vx'):g} (v_x) and {g('sz3_bound_xi_x'):g} (xi_x) of each frame's maximum")
            if run['outer_stride'] > 1:
                store += (f"; x > {x[run['i_split']]:g} w stored at {run['outer_stride']} x the spacing "
                          f"({run['outer_stride'] * (x[1] - x[0]):.3g} w), restored by cubic interpolation on reading")
        else:
            store = f"file format 2: float32 with {g('mantissa_bits', 12)}-bit mantissas, gzip"
        lines += [row('stored half', 'x >= 0 (qr.mirror_sausage adds x < 0); z >= z0 (the train towards +z)'),
                  row('solver', f"dx = {g('dx'):.4g} w, dz = {g('dz'):.4g} w, dt = {g('dt'):g} w/C_Ai (grid refinement "
                                f"{g('refinement_x', 1)} x {g('refinement_z', 1)}), order {g('order', 4)}; {g('solver', '')}"),
                  row('storage', store)]
    return '\n'.join(lines)


def _batch_entries(index):
    """The runs of a batch index (index_batch<b>.json, runs in order), each with its 'sobol_index' = its number in the
    whole grid: the entry's 'grid_number' (indexes since 21 Dec 2026), else the batch's first point plus the run's
    position (indexes written without it)."""
    runs = index.get('runs', [])
    first = index['batch'].get('first_point') if isinstance(index.get('batch'), dict) else None
    out = []
    for i, e in enumerate(runs):
        n = e.get('sobol_index', e.get('grid_number', None if first is None else first + i))
        out.append(e if n is None else dict(e, sobol_index=n))
    return out


def dataset_runs(source):
    """All runs found in `source`: one batch file, or a folder holding batch files (in it or in batches/), unpacked runs
    (*.h5 in it, in runs/, or in runs/ of its subfolders, e.g. unpacked batches) and optionally index.json. A list of
    dicts with the run's parameters (rho_ratio, p, w_x, w_z, ...), 'path' and 'member' for load(path, member), and
    'batch' (batch file name, or None for an unpacked run file). Only runs whose files are present are listed."""
    if os.path.isfile(source) and source.endswith('.tar'):
        mem = tar_members(source)
        idx = [m for m in mem if os.path.basename(m).startswith('index') and m.endswith('.json')]
        entries = []
        if idx:
            with _Member(source, *mem[idx[0]]) as fh:
                entries = _batch_entries(json.loads(fh.read().decode()))
        known = {e['file'] for e in entries}
        entries += [dict(file=m, **_params_from_name(m)) for m in mem if m.endswith('.h5') and m not in known]
        return [dict(e, path=source, member=e['file'], batch=os.path.basename(source)) for e in entries if e['file'] in mem]
    folder = source
    tars = {os.path.basename(p): p for p in sorted(glob.glob(os.path.join(folder, '*.tar')) +
                                                   glob.glob(os.path.join(folder, 'batches', '*.tar')))}
    out, done = [], set()
    if os.path.exists(os.path.join(folder, 'index.json')):              # the whole dataset's index: use what is present
        for e in json.load(open(os.path.join(folder, 'index.json')))['runs']:
            if e.get('batch') in tars:
                out.append(dict(e, path=tars[e['batch']], member=e['file']))
                done.add(e['file'])
    for name, p in tars.items():                                         # batch files the index does not list
        out += [e for e in dataset_runs(p) if e['file'] not in done]
        done.update(e['file'] for e in out)
    dirs = [folder] + sorted(d for d in glob.glob(os.path.join(folder, '*')) if os.path.isdir(d))
    for d in dirs:                                                       # unpacked runs, with their batch index if any
        info = {}
        for ip in glob.glob(os.path.join(d, 'index*.json')):
            try:
                info.update({e['file']: e for e in _batch_entries(json.load(open(ip)))})
            except (ValueError, KeyError):
                pass
        files = glob.glob(os.path.join(d, 'runs', '*.h5')) + (glob.glob(os.path.join(d, '*.h5')) if d == folder else [])
        for fp in sorted(files):
            f = 'runs/' + os.path.basename(fp)
            if f not in done:
                out.append(dict(info.get(f, dict(file=f, **_params_from_name(fp))), file=f, path=fp, member=None,
                                batch=None))
                done.add(f)
    return out


def _params_from_name(name):
    """rho_ratio, p, w_x, w_z from a run file name rho<R>_p<p>_wx<wx>_wz<wz>.h5."""
    parts = os.path.basename(name)[:-3].split('_')
    try:
        return dict(rho_ratio=float(parts[0][3:]), p=float(parts[1][1:]), w_x=float(parts[2][2:]), w_z=float(parts[3][2:]))
    except (IndexError, ValueError):
        return {}


def ddx_odd(F, h):
    """d/dx along axis -2 of a field odd in x about index 0; one-sided at the last two points."""
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[-2]
    Fe = np.concatenate([-F[..., 2:0:-1, :], F], axis=-2)        # rows -2, -1, 0, ..., n-1
    d = np.empty_like(F)
    d[..., :n - 2, :] = (Fe[..., 0:n - 2, :] - 8 * Fe[..., 1:n - 1, :] + 8 * Fe[..., 3:n + 1, :] - Fe[..., 4:n + 2, :]) / (12 * h)
    d[..., n - 2, :] = (3 * F[..., n - 1, :] + 10 * F[..., n - 2, :] - 18 * F[..., n - 3, :] + 6 * F[..., n - 4, :]
                        - F[..., n - 5, :]) / (12 * h)
    d[..., n - 1, :] = (25 * F[..., n - 1, :] - 48 * F[..., n - 2, :] + 36 * F[..., n - 3, :] - 16 * F[..., n - 4, :]
                        + 3 * F[..., n - 5, :]) / (12 * h)
    return d


def ddz_even(F, h):
    """d/dz along the last axis of a field even in z about index 0; one-sided at the last two points."""
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[-1]
    Fe = np.concatenate([F[..., 2:0:-1], F], axis=-1)
    d = np.empty_like(F)
    d[..., :n - 2] = (Fe[..., 0:n - 2] - 8 * Fe[..., 1:n - 1] + 8 * Fe[..., 3:n + 1] - Fe[..., 4:n + 2]) / (12 * h)
    d[..., n - 2] = (3 * F[..., n - 1] + 10 * F[..., n - 2] - 18 * F[..., n - 3] + 6 * F[..., n - 4] - F[..., n - 5]) / (12 * h)
    d[..., n - 1] = (25 * F[..., n - 1] - 48 * F[..., n - 2] + 36 * F[..., n - 3] - 16 * F[..., n - 4] + 3 * F[..., n - 5]) / (12 * h)
    return d


def derive(name, xi, rho0, dx, dz):
    """Derived field `name` from xi_x frames xi (..., x, z) on the stored grid (spacings dx and dz), float64."""
    if name == 'rho_prime':
        return -ddx_odd(rho0[:, None] * np.asarray(xi, dtype=np.float64), dx)
    if name == 'bx':
        return ddz_even(xi, dz)
    if name == 'bz':
        return -ddx_odd(xi, dx)
    if name == 'rho_total':
        r = derive('rho_prime', xi, rho0, dx, dz)
        return rho0[:, None] + _total_scale(r[..., 0, :], rho0)[..., None, None] * r
    raise ValueError(f'unknown derived field {name}')


def _total_scale(axis, rho0):
    """Factor a for rho_total, per frame: max |a rho'/rho0| over z on the axis = TOTAL_AXIS_AMPLITUDE (0 if rho' = 0).
    axis: rho'/rho_e on x = 0, shape (..., z)."""
    m = np.max(np.abs(axis), axis=-1) / rho0[0]
    return np.where(m > 0, TOTAL_AXIS_AMPLITUDE / np.where(m > 0, m, 1.0), 0.0)


def _lagrange(nodes, u):
    """Weights of 4-point Lagrange interpolation at u from the given nodes."""
    w = []
    for i, a in enumerate(nodes):
        c = 1.0
        for j, b in enumerate(nodes):
            if j != i:
                c *= (u - b) / (a - b)
        w.append(c)
    return w


def rebuild(inner, outer, i_split, stride):
    """Full x grid (frames, n_x, n_z) from the inner part (points 0 .. i_split) and the outer part (every stride-th point
    from i_split to the end); the points between outer points by cubic (4-point Lagrange) interpolation in x, centred
    except in the last interval. Returns float32."""
    nf, _, nz = inner.shape
    M = outer.shape[1]
    s = stride
    out = np.empty((nf, i_split + s * (M - 1) + 1, nz), dtype=np.float32)
    out[:, :i_split + 1] = inner
    out[:, i_split::s] = outer
    # coarse nodes q = -1, 0, ..., M-1 at fine indices i_split + s q; node -1 is an inner point
    C = np.concatenate([inner[:, i_split - s:i_split - s + 1], outer], axis=1).astype(np.float64)   # C[q + 1]
    m = np.arange(M - 2)                                   # centred intervals [q, q+1] with nodes q-1 .. q+2
    for j in range(1, s):
        u = j / s
        w = _lagrange((-1, 0, 1, 2), u)
        out[:, i_split + s * m + j] = w[0] * C[:, m] + w[1] * C[:, m + 1] + w[2] * C[:, m + 2] + w[3] * C[:, m + 3]
        e = _lagrange((-2, -1, 0, 1), u)                   # last interval [M-2, M-1]: nodes M-4 .. M-1
        out[:, i_split + s * (M - 2) + j] = e[0] * C[:, M - 3] + e[1] * C[:, M - 2] + e[2] * C[:, M - 1] + e[3] * C[:, M]
    return out


def _frame_index(run, frames):
    idx = np.arange(len(run['t']))[frames]
    return idx, np.ndim(idx) == 0


def stored(run, key, frames=slice(None)):
    """v_x (key 'vx') or xi_x (key 'xi_x') at the given frames, float32, shape (frames, x, z) on the full grid."""
    idx, scalar = _frame_index(run, frames)
    idx = np.atleast_1d(idx)
    uniq, inv = np.unique(idx, return_inverse=True)
    sel = slice(int(uniq[0]), int(uniq[-1]) + 1) if len(uniq) == uniq[-1] - uniq[0] + 1 else list(uniq)
    with _open(run) as f:
        g = f['window']
        try:
            if run['format'] == 2:
                a = g[key][sel].astype(np.float32)
            elif run['outer_stride'] == 1:
                a = g[key + '_n'][sel]
            else:
                a = rebuild(g[key + '_n_inner'][sel], g[key + '_n_outer'][sel], run['i_split'], run['outer_stride'])
        except OSError as err:
            if run['format'] == 3 and 'hdf5plugin' not in sys.modules:
                raise ImportError('file format 3 is compressed with SZ3: pip install hdf5plugin') from err
            raise
        if run['format'] == 3:
            s = run['absmax'][key][uniq].astype(np.float32)
            s[s == 0] = 1.0
            a *= s[:, None, None]
    a = a[inv] if len(inv) != len(uniq) or np.any(inv != np.arange(len(inv))) else a
    return a[0] if scalar else a


def field(run, name, frames=slice(None)):
    """Field `name` (one of FIELDS) at the given frames (index, slice or list), float32, shape (frames, x, z) or (x, z)
    for a single frame. Derived fields are computed in float64, BATCH frames at a time."""
    if name not in FIELDS:
        raise ValueError(f'field must be one of {FIELDS}')
    a = stored(run, 'vx' if name == 'vx' else 'xi_x', frames)
    if name in ('vx', 'xi_x'):
        return a
    dx, dz = run['x'][1] - run['x'][0], run['z'][1] - run['z'][0]
    if a.ndim == 2:
        return derive(name, a, run['rho0'], dx, dz).astype(np.float32)
    out = np.empty(a.shape, dtype=np.float32)
    for i0 in range(0, a.shape[0], BATCH):
        out[i0:i0 + BATCH] = derive(name, a[i0:i0 + BATCH], run['rho0'], dx, dz)
    return out


def mirror_sausage(a, name):
    """Extend a field (..., x, z) from x >= 0 to the full slab, -x_win to x_win, by the sausage symmetry:
    v_x, xi_x and B_x are odd in x; rho', the total density and B_z are even."""
    s = -1.0 if ODD_IN_X[name] else 1.0
    return np.concatenate([s * a[..., :0:-1, :], a], axis=-2)


def _dx_point(get, j, n, h):
    if j <= n - 3:
        return (get(j - 2) - 8 * get(j - 1) + 8 * get(j + 1) - get(j + 2)) / (12 * h)
    if j == n - 2:
        return (3 * get(n - 1) + 10 * get(n - 2) - 18 * get(n - 3) + 6 * get(n - 4) - get(n - 5)) / (12 * h)
    return (25 * get(n - 1) - 48 * get(n - 2) + 36 * get(n - 3) - 16 * get(n - 4) + 3 * get(n - 5)) / (12 * h)


def point_series(name, xi, rho0, j, k, dx, dz):
    """Derived field `name` at the stored point (j, k) for every frame of the xi_x cube xi (frames, x, z), with the same
    differences as derive() (symmetry ghosts, one-sided at the last two points). float64."""
    nx, nz = xi.shape[1], xi.shape[2]
    get = lambda jj, kk: (-1.0 if jj < 0 else 1.0) * xi[:, abs(jj), abs(kk)].astype(np.float64)
    if name == 'bx':
        return _dx_point(lambda kk: get(j, kk), k, nz, dz)
    if name == 'bz':
        return -_dx_point(lambda jj: get(jj, k), j, nx, dx)
    if name in ('rho_prime', 'rho_total'):
        r = -_dx_point(lambda jj: rho0[abs(jj)] * get(jj, k), j, nx, dx)
        if name == 'rho_total':                      # scale of each frame from rho' on the axis, as in derive()
            axis = derive('rho_prime', xi[:, :6, :], rho0[:6], dx, dz)[:, 0, :]
            return rho0[j] + _total_scale(axis, rho0) * r
        return r
    raise ValueError(f'unknown derived field {name}')


def series(run, name, j, k):
    """Field `name` at the stored point (x[j], z[k]) for every frame, float64 (reads the whole stored field)."""
    if name in ('vx', 'xi_x'):
        return stored(run, name)[:, j, k].astype(np.float64)
    return point_series(name, stored(run, 'xi_x'), run['rho0'], j, k, run['x'][1] - run['x'][0], run['z'][1] - run['z'][0])


if __name__ == '__main__':
    print(__doc__)
