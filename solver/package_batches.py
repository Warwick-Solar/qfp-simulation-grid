"""Batches of the QFP simulation grid: pack complete batches of run files into tar files (used by run_grid.py).

Run on its own:  python package_batches.py      (packs every complete batch of loose run files in DATASET_DIR)

Batch b holds the design points b*BATCH ... (b+1)*BATCH - 1 of the Sobol sequence (index.json, design.points, in
sequence order). With BATCH a power of 2 every such aligned batch is itself a stratified sample: each parameter's range,
cut into BATCH equal intervals, holds exactly one of its runs. So any batch is a small grid over the whole parameter
space, and batches 0 .. k-1 together are the design with k*BATCH runs.

A batch is one uncompressed tar file, batches/<NAME>_batch<b>_runs<first>-<last>.tar, holding runs/*.h5,
index_batch<b>.json (its runs) and the reading and viewing scripts with the README. The runs are already compressed, so
the tar adds nothing to their size, and each run lies in the tar as one block of bytes: qfp_grid_read.py and
qfp_grid_view.py read runs straight from a batch without unpacking it (tar -xf unpacks it into plain run files). The tar
is checked against the run files and only then are the loose run files deleted. batches/batches.json lists every batch
with its runs, size and SHA-256 checksum. Tar rather than zip, because data repositories such as Harvard Dataverse
unpack uploaded zip files into their contents.
"""
import os, sys, json, hashlib, tarfile, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ------------------------------------------------ parameters (standalone use) --------------------------------------
DATASET_DIR = os.path.join(HERE, '..', 'results', 'grid_test_f3')      # folder with index.json and runs/
BATCH = 8                      # runs per batch: a power of 2; must be the BATCH that run_grid.py uses for this dataset
# -------------------------------------------------------------------------------------------------------------------
NAME = 'qfp_grid'
EXTRA = ('README.md', 'qfp_grid_read.py', 'qfp_grid_view.py', 'qfp_grid_view.html', 'example_read_batch.py')   # in every batch
IN_REPOSITORY = {'README.md': 'docs/README_in_batches.md', 'qfp_grid_read.py': 'reader/qfp_grid_read.py',
                 'qfp_grid_view.py': 'viewer/qfp_grid_view.py', 'qfp_grid_view.html': 'viewer/qfp_grid_view.html',
                 'example_read_batch.py': 'example/example_read_batch.py'}      # where they are in the GitHub repository


EXAMPLE_SETTING = "BATCH = None                   # a batch (its .tar file or unpacked folder) or a folder of batches,"


def extra_source(src_dir, fn):
    """Path of the file fn (one of EXTRA) to take from src_dir: if src_dir is the solver/ folder of the GitHub
    repository (with ../reader/qfp_grid_read.py), the file in its own folder there (IN_REPOSITORY); otherwise the
    file in src_dir itself (all scripts in one folder, as inside a batch). None if it is missing."""
    if os.path.exists(os.path.join(src_dir, '..', 'reader', 'qfp_grid_read.py')):
        p = os.path.join(src_dir, '..', *IN_REPOSITORY[fn].split('/'))
    else:
        p = os.path.join(src_dir, fn)
    return p if os.path.exists(p) else None


def copy_extra(src_dir, dst_dir):
    """Copy the files EXTRA from src_dir (all scripts in one folder, or the solver/ folder of the GitHub repository:
    see extra_source) to dst_dir (the dataset folder, from which every batch takes them). In the example script the
    setting BATCH is reset to None, so that users get it reading its own folder (the unpacked batch) whatever it was
    set to for local tests."""
    import shutil
    for fn in EXTRA:
        src = extra_source(src_dir, fn)
        if src is None:
            continue
        if fn == 'example_read_batch.py':
            text = open(src).read().split('\n')
            text = [EXAMPLE_SETTING if line.startswith('BATCH =') else line for line in text]
            with open(os.path.join(dst_dir, fn), 'w') as f:
                f.write('\n'.join(text))
        else:
            shutil.copy2(src, os.path.join(dst_dir, fn))


def set_run_numbers(path, grid_number, batch_number, number_in_batch):
    """Write the run's numbers into the attributes of its file: grid_number (in the whole grid, as in the batch file
    names), batch_number and number_in_batch. Only attributes change; the compressed fields are not touched."""
    import h5py
    with h5py.File(path, 'r+') as f:
        f.attrs['grid_number'] = int(grid_number)
        f.attrs['batch_number'] = int(batch_number)
        f.attrs['number_in_batch'] = int(number_in_batch)


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def batch_name(b, batch):
    return f'{NAME}_batch{b:03d}_runs{b * batch:05d}-{(b + 1) * batch - 1:05d}.tar'


def load_manifest(dataset_dir):
    p = os.path.join(dataset_dir, 'batches', 'batches.json')
    return json.load(open(p)) if os.path.exists(p) else dict(batches=[])


def save_manifest(dataset_dir, man):
    p = os.path.join(dataset_dir, 'batches', 'batches.json')
    man['batches'].sort(key=lambda m: m['batch'])
    man['updated'] = datetime.datetime.now().isoformat(timespec='seconds')
    json.dump(man, open(p + '.part', 'w'), indent=1)
    os.replace(p + '.part', p)


def pack_batch(dataset_dir, b, batch, entries, file_format, extra_dir=None, remove_loose=True):
    """Pack the run files of batch b (entries: index entries with 'file' = 'runs/<name>.h5', in Sobol order) into
    batches/<tar>, check it, record it in batches/batches.json and delete the loose run files. Returns the manifest entry."""
    bdir = os.path.join(dataset_dir, 'batches')
    os.makedirs(bdir, exist_ok=True)
    name = batch_name(b, batch)
    path = os.path.join(bdir, name)
    for i, e in enumerate(entries):                                      # the numbers, in each run file and its entry
        set_run_numbers(os.path.join(dataset_dir, e['file']), b * batch + i, b, i)
    entries = [dict(e, batch=name, grid_number=b * batch + i, bytes=os.path.getsize(os.path.join(dataset_dir, e['file'])))
               for i, e in enumerate(entries)]
    sub = dict(batch=dict(number=b, size=batch, first_point=b * batch, last_point=(b + 1) * batch - 1, file=name),
               file_format=file_format, runs=entries)
    tmp_json = path + '.index.json'
    with open(tmp_json, 'w') as f:
        json.dump(sub, f, indent=1)
    with tarfile.open(path + '.part', 'w', format=tarfile.PAX_FORMAT) as t:
        t.add(tmp_json, arcname=f'index_batch{b:03d}.json')
        for fn in EXTRA:
            src = os.path.join(extra_dir or dataset_dir, fn)
            if os.path.exists(src):
                t.add(src, arcname=fn)
        for e in entries:
            t.add(os.path.join(dataset_dir, e['file']), arcname=e['file'])
    os.remove(tmp_json)
    with tarfile.open(path + '.part', 'r:') as t:                         # check: every run in full
        sizes = {m.name: m.size for m in t.getmembers()}
    for e in entries:
        if sizes.get(e['file']) != os.path.getsize(os.path.join(dataset_dir, e['file'])):
            raise IOError(f'{name}: {e["file"]} was not packed in full; the loose run files are kept')
    os.replace(path + '.part', path)
    m = dict(batch=b, file=name, bytes=os.path.getsize(path), sha256=sha256(path), first_point=b * batch,
             last_point=(b + 1) * batch - 1, file_format=file_format,
             created=datetime.datetime.now().isoformat(timespec='seconds'), runs=entries)
    man = load_manifest(dataset_dir)
    man.update(batch_size=batch, file_format=file_format)
    man['batches'] = [x for x in man['batches'] if x['batch'] != b] + [m]
    save_manifest(dataset_dir, man)
    if remove_loose:
        for e in entries:
            os.remove(os.path.join(dataset_dir, e['file']))
    return m


def main():
    """Pack every batch whose runs are all present as loose files in DATASET_DIR/runs (in the current file format)."""
    from qfp_grid_solver import run_file_name, FILE_FORMAT
    import h5py
    index = json.load(open(os.path.join(DATASET_DIR, 'index.json')))
    points = index['design']['points']
    by_file = {r['file']: r for r in index['runs']}
    for b in range(len(points) // BATCH):
        files = ['runs/' + run_file_name(q['rho_ratio'], q['p'], q['w_x'], q['w_z'])
                 for q in points[b * BATCH:(b + 1) * BATCH]]
        ok = all(os.path.exists(os.path.join(DATASET_DIR, f)) for f in files)
        if ok:
            for f in files:
                with h5py.File(os.path.join(DATASET_DIR, f), 'r') as h:
                    ok &= str(h.attrs.get('file_format', '')) == FILE_FORMAT
        if ok:
            m = pack_batch(DATASET_DIR, b, BATCH, [by_file[f] for f in files], FILE_FORMAT)
            print(f'{m["file"]}: {m["bytes"] / 1e9:.2f} GB')


if __name__ == '__main__':
    main()
