"""Make the sample batch of this repository from a batch file of the full grid.

Run:  python make_sample_batch.py      (paths below are relative to this script's folder)

Takes the first N_RUNS runs of SOURCE, a batch file of the full grid (batch 0 gives runs 0 to N_RUNS - 1 of the grid),
and packs them, byte for byte, into one batch file in OUT, with its batch index and the scripts and README that every
batch of the grid carries (taken from this repository; the example's BATCH setting reset to None). Also writes
index.json (the sample's runs and the grid's design, whose ranges the viewer's sliders use) and batches.json (size and
SHA-256 checksum of the sample batch). With SOURCE batch 0 and N_RUNS a power of 2, the sample is the start of the
Sobol sequence, and so itself a stratified sample of the parameter space.
"""
import os, sys, io, copy, json, tarfile, datetime

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------- PARAMETERS -----------------------------------------------
SOURCE = '~/QFP_grid_data/batches/qfp_grid_batch000_runs00000-00255.tar'   # a batch file of the full grid
DATASET_INDEX = '~/QFP_grid_data/index.json'   # the full grid's index.json (for the design); None: leave it out
N_RUNS = 16                                    # the first N_RUNS runs of SOURCE
REPO = '..'                                    # the repository, whose README and scripts go into the batch
OUT = '.'                                      # where the sample goes
# ------------------------------------------------------------------------------------------------------------

path = lambda p: os.path.normpath(os.path.join(HERE, os.path.expanduser(p)))
SOLVER = os.path.join(path(REPO), 'solver')
sys.path.insert(0, SOLVER)
import package_batches as pb               # noqa: E402  (NAME, EXTRA, EXAMPLE_SETTING, extra_source, sha256)


def extra_bytes(fn):
    """The bytes of a file that every batch carries, as packed: from the repository (README.md from
    docs/README_in_batches.md, the scripts from reader/, viewer/ and example/); in the example, BATCH = None."""
    src = pb.extra_source(SOLVER, fn)
    data = open(src, 'rb').read()
    if fn == 'example_read_batch.py':
        lines = data.decode().split('\n')
        data = '\n'.join(pb.EXAMPLE_SETTING if l.startswith('BATCH =') else l for l in lines).encode()
    return data, os.path.getmtime(src)


def anonymous(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ''
    ti.mode = 0o644
    return ti


def main():
    source, out = path(SOURCE), path(OUT)
    now = datetime.datetime.now().isoformat(timespec='seconds')
    with tarfile.open(source, 'r:') as src:
        members = {m.name: m for m in src.getmembers()}
        iname = next(n for n in members if os.path.basename(n).startswith('index_batch') and n.endswith('.json'))
        index = json.load(src.extractfile(members[iname]))
        b, size, first = index['batch']['number'], index['batch']['size'], index['batch']['first_point']
        entries = index['runs'][:N_RUNS]
        numbers = [e.get('grid_number') for e in entries]
        if numbers != list(range(first, first + N_RUNS)):
            raise ValueError(f'{os.path.basename(source)}: its first {N_RUNS} runs are not runs {first} to '
                             f'{first + N_RUNS - 1} of the grid in order')
        last = first + N_RUNS - 1
        name = f'{pb.NAME}_batch{b:03d}_runs{first:05d}-{last:05d}.tar'
        entries = [dict(e, batch=name) for e in entries]
        sub = dict(index, batch=dict(number=b, size=N_RUNS, first_point=first, last_point=last, file=name,
                                     sample_of=f'the first {N_RUNS} runs of {os.path.basename(source)} ({size} runs)'),
                   runs=entries)

        os.makedirs(out, exist_ok=True)
        dst_path = os.path.join(out, name)
        with tarfile.open(dst_path + '.part', 'w', format=tarfile.PAX_FORMAT) as dst:
            for fn in pb.EXTRA:                                               # README and scripts first
                data, mtime = extra_bytes(fn)
                ti = anonymous(tarfile.TarInfo(fn))
                ti.size, ti.mtime = len(data), mtime
                dst.addfile(ti, io.BytesIO(data))
            for e in entries:                                                 # the runs, byte for byte
                m = members[e['file']]
                dst.addfile(anonymous(copy.copy(m)), src.extractfile(m))
            data = json.dumps(sub, indent=1).encode()                         # the batch index last, as in the grid
            ti = anonymous(tarfile.TarInfo(f'index_batch{b:03d}.json'))
            ti.size, ti.mtime = len(data), datetime.datetime.now().timestamp()
            dst.addfile(ti, io.BytesIO(data))

        with tarfile.open(dst_path + '.part', 'r:') as chk:                   # check: every run identical
            import hashlib
            digest = lambda f: hashlib.sha256(f.read()).hexdigest()
            for e in entries:
                if digest(chk.extractfile(e['file'])) != digest(src.extractfile(members[e['file']])):
                    raise IOError(f'{e["file"]} differs from the source; the sample is left as {name}.part')
    os.replace(dst_path + '.part', dst_path)

    nbytes = os.path.getsize(dst_path)
    man = dict(batch_size=N_RUNS, file_format=index.get('file_format'), updated=now,
               batches=[dict(batch=b, file=name, bytes=nbytes, sha256=pb.sha256(dst_path), first_point=first,
                             last_point=last, file_format=index.get('file_format'), created=now,
                             sample_of=sub['batch']['sample_of'], runs=entries)])
    json.dump(man, open(os.path.join(out, 'batches.json'), 'w'), indent=1)

    if DATASET_INDEX:
        full = json.load(open(path(DATASET_INDEX)))
        design = dict(full['design'], n_runs=N_RUNS, points=full['design']['points'][first:last + 1],
                      note=f'points {first} to {last} of the design of {full["design"]["n_runs"]} runs')
        runs = sorted((r for r in full['runs'] if first <= r['grid_number'] <= last), key=lambda r: r['grid_number'])
        small = {k: v for k, v in full.items() if k not in ('runs', 'design')}
        small.update(dataset=f'{full["dataset"]}: sample of runs {first} to {last}', batch_size=N_RUNS, updated=now,
                     design=design, runs=[dict(r, batch=name) for r in runs])
        json.dump(small, open(os.path.join(out, 'index.json'), 'w'), indent=1)

    print(f'{name}: {N_RUNS} runs, {nbytes / 1e6:.1f} MB (runs identical to {os.path.basename(source)})')


if __name__ == '__main__':
    main()
