"""Viewer for the QFP simulation grid: runs a small web server on this computer and opens the viewer in the browser.

Run:  python qfp_grid_view.py <batch file .tar | dataset folder | folder of run files>      (Ctrl+C stops it)
      python qfp_grid_view.py                     (the dataset folder this script is in, or the current folder)

The browser cannot decompress the SZ3-compressed run files, so this script reads them (qfp_grid_read.py, with h5py and
hdf5plugin) and sends the frames to the page qfp_grid_view.html; nothing leaves this computer (the server listens on
127.0.0.1 only). Runs are read straight from batch files without unpacking. Four sliders (log scales over the design
ranges) choose the run: releasing a slider opens the run nearest to its value, with the other parameters as close as
possible to the current run; the runs can be limited to one batch. Then choose a field (v_x, xi_x stored; derived as in
qfp_grid_read.py: rho'/rho_e, the total density rho/rho_e = rho0 + rho' with rho' scaled in each frame so that its largest
value on the axis is qfp_grid_read.TOTAL_AXIS_AMPLITUDE of rho0, B_x/B0, B_z/B0); click on the map for the time series and
wavelet power at a point. Opening a run decompresses it once
(about a second for the largest runs); the two most recent runs stay in memory.
Requires numpy, h5py and hdf5plugin (pip install numpy h5py hdf5plugin), and qfp_grid_read.py in this folder (as inside
every batch) or, in the GitHub repository, in ../reader.
"""
import os, sys, json, threading, time, webbrowser, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'reader')]    # the reader: here (in a batch) or ../reader (repository)
import qfp_grid_read as qr

# ------------------------------------------------ parameters ------------------------------------------------
PORT = 0                       # 0 = any free port
KEEP_RUNS = 2                  # decompressed runs kept in memory
OPEN_BROWSER = True
# -------------------------------------------------------------------------------------------------------------
FIELD_KEY = {'vx': 'vx', 'xi': 'xi_x', 'rho': 'rho_prime', 'rhotot': 'rho_total', 'bx': 'bx', 'bz': 'bz'}


class Catalogue:
    """The runs of the given source, grouped into batches."""
    def __init__(self, source):
        self.source = os.path.abspath(source)
        runs = qr.dataset_runs(self.source)
        if not runs:
            raise SystemExit(f'no runs found in {source}')
        groups = {}
        for r in runs:
            groups.setdefault(r.get('batch') or 'loose run files', []).append(r)
        self.batches = []
        for name in sorted(groups, key=lambda n: (n == 'loose run files', n)):
            rs = sorted(groups[name], key=lambda r: tuple(r.get(k, 0) for k in ('rho_ratio', 'p', 'w_x', 'w_z')))
            self.batches.append(dict(name=name, runs=rs))
        self.runs = [r for b in self.batches for r in b['runs']]
        for i, r in enumerate(self.runs):
            r['id'] = i
        by_batch = {}                                            # each run's number in its batch, from the grid numbers
        for r in runs:
            if r.get('sobol_index') is not None:
                by_batch.setdefault(r.get('batch') or os.path.dirname(os.path.dirname(os.path.abspath(r['path']))), []).append(r)
        for rs in by_batch.values():
            for i, r in enumerate(sorted(rs, key=lambda r: r['sobol_index'])):
                r['in_batch'] = i

    def ranges(self):
        """Slider ranges: the design ranges of the dataset (index.json), else the runs' extent."""
        p = os.path.join(self.source, 'index.json')
        if os.path.isfile(p):
            R = json.load(open(p)).get('design', {}).get('ranges')
            if R:
                return {k: [float(v[0]), float(v[1])] for k, v in R.items()}
        out = {}
        for k in ('rho_ratio', 'p', 'w_x', 'w_z'):
            v = [r[k] for r in self.runs if r.get(k)]
            lo, hi = min(v), max(v)
            if hi <= lo:
                lo, hi = lo / 1.1, hi * 1.1
            out[k] = [lo, hi]
        return out

    def listing(self):
        keys = ('id', 'file', 'batch', 'rho_ratio', 'p', 'w_x', 'w_z', 'sobol_index', 'in_batch', 'bytes')
        return dict(source=self.source, ranges=self.ranges(),
                    batches=[dict(name=b['name'], runs=[{k: r.get(k) for k in keys} for r in b['runs']])
                             for b in self.batches])


class Runs:
    """Decompressed stored fields of the most recently opened runs."""
    def __init__(self, cat):
        self.cat, self.cache, self.lock = cat, {}, threading.Lock()

    def get(self, rid):
        with self.lock:
            if rid in self.cache:
                self.cache[rid]['used'] = time.time()
                return self.cache[rid]
            e = self.cat.runs[rid]
            t0 = time.time()
            run = qr.load(e['path'], e['member'])
            vx, xi = qr.stored(run, 'vx'), qr.stored(run, 'xi_x')
            item = dict(run=run, vx=vx, xi=xi, entry=e, load_s=time.time() - t0, used=time.time())
            while len(self.cache) >= KEEP_RUNS:
                del self.cache[min(self.cache, key=lambda k: self.cache[k]['used'])]
            self.cache[rid] = item
            return item

    @staticmethod
    def meta(item):
        run, e = item['run'], item['entry']
        A = run['attrs']
        att = {k: (float(A[k]) if np.ndim(A[k]) == 0 and isinstance(A[k], (int, float, np.number)) else str(A[k]))
               for k in ('rho_ratio', 'p', 'w_x', 'w_z', 'C_Ae', 'Lx', 'Lz', 'dx', 'dz', 'dt', 'dt_window', 'courant',
                         'order', 'refinement_x', 'refinement_z', 'file_format') if k in A}
        run_max = {f: float(np.max(run['absmax'][k])) for f, k in FIELD_KEY.items() if k in run['absmax']}
        return dict(file=e['file'], batch=e.get('batch'), x=run['x'].tolist(), z=run['z'].tolist(), t=run['t'].tolist(),
                    rho0=run['rho0'].tolist(), runMax=run_max, attrs=att, load_s=round(item['load_s'], 2),
                    axisAmplitude=qr.TOTAL_AXIS_AMPLITUDE,
                    bytes=e.get('bytes'))


def frame(item, f, i):
    run = item['run']
    if f == 'vx':
        return item['vx'][i]
    if f == 'xi':
        return item['xi'][i]
    dx, dz = run['x'][1] - run['x'][0], run['z'][1] - run['z'][0]
    return qr.derive(FIELD_KEY[f], item['xi'][i], run['rho0'], dx, dz).astype(np.float32)


def series(item, f, j, k):
    run = item['run']
    if f in ('vx', 'xi'):
        return item[f][:, j, k].astype(np.float32)
    dx, dz = run['x'][1] - run['x'][0], run['z'][1] - run['z'][0]
    if f == 'rhotot':                                # total density: its relative perturbation rho'/rho0 at the point
        return (qr.point_series('rho_prime', item['xi'], run['rho0'], j, k, dx, dz) / run['rho0'][j]).astype(np.float32)
    return qr.point_series(FIELD_KEY[f], item['xi'], run['rho0'], j, k, dx, dz).astype(np.float32)


def make_handler(cat, runs, page):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            try:
                if u.path == '/favicon.ico':
                    return self.send(b'', 'image/x-icon', 204)
                if u.path in ('/', '/index.html'):
                    return self.send(page, 'text/html; charset=utf-8')
                if u.path == '/api/catalogue':
                    return self.send(json.dumps(cat.listing()).encode(), 'application/json')
                if u.path == '/api/run':
                    return self.send(json.dumps(Runs.meta(runs.get(int(q['id'])))).encode(), 'application/json')
                if u.path == '/api/frame':
                    a = frame(runs.get(int(q['id'])), q['f'], int(q['i']))
                    return self.send(np.ascontiguousarray(a, dtype='<f4').tobytes(), 'application/octet-stream')
                if u.path == '/api/series':
                    a = series(runs.get(int(q['id'])), q['f'], int(q['j']), int(q['k']))
                    return self.send(np.ascontiguousarray(a, dtype='<f4').tobytes(), 'application/octet-stream')
                self.send(b'not found', 'text/plain', 404)
            except Exception as err:                         # report to the page instead of dropping the connection
                self.send(f'{type(err).__name__}: {err}'.encode(), 'text/plain; charset=utf-8', 500)
    return H


def main():
    if len(sys.argv) > 1:
        source = sys.argv[1]
    else:
        source = HERE if (os.path.exists(os.path.join(HERE, 'index.json')) or
                          any(f.endswith('.tar') for f in os.listdir(HERE))) else os.getcwd()
    cat = Catalogue(source)
    page = open(os.path.join(HERE, 'qfp_grid_view.html'), 'rb').read()
    srv = ThreadingHTTPServer(('127.0.0.1', PORT), make_handler(cat, Runs(cat), page))
    url = f'http://127.0.0.1:{srv.server_address[1]}/'
    n = sum(len(b['runs']) for b in cat.batches)
    print(f'{n} runs in {len(cat.batches)} batch(es) from {cat.source}\nviewer: {url}   (Ctrl+C to stop)', flush=True)
    if OPEN_BROWSER:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('stopped')


if __name__ == '__main__':
    main()
