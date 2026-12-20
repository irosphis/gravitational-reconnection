"""One cached run per grid and twist amplitude for Figures 1 and 2."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.interpolate import RectBivariateSpline

from .adm import EPS, GRID, TIMES, TWISTS, Parameters, Solver
from .fields import C, FieldSlice

ROOT = Path(__file__).resolve().parent
COLUMNS = ('t', 'ell_s', 'bz_0', 'r_min', 'dz', 'ham_rms', 'max_speed_squared', 'max_iuF_abs')


def run_dir(p):
    suffix = '' if p.eps == EPS else f'_eps{p.eps:g}'
    return ROOT / f'N{p.n}{suffix}'


def fingerprint(p):
    """Invalidate numerical caches on changes to physics, diagnostics or dependencies."""
    digest = sha256(json.dumps([asdict(p), np.__version__, scipy.__version__]).encode())
    for name in ('adm.py', 'fields.py', 'runs.py'):
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def crossing_time(rows):
    for left, right in zip(rows, rows[1:]):
        if left['ell_s'] < C <= right['ell_s']:
            fraction = (C-left['ell_s']) / (right['ell_s']-left['ell_s'])
            return left['t'] + fraction*(right['t']-left['t'])
    raise ValueError('No upward threshold crossing in the sampled interval')


def slice_name(t):
    return f'slice_{t:+.3f}.npz'


def save_slice(folder, t, x, g, k, field, curves):
    # Keep the metric for the independent 3D integrator. No pickle objects.
    np.savez_compressed(folder / slice_name(t), x=x, y=x, ell=field.ell, metric=g, k=k,
                        targets=[dst for _, dst, _ in curves], xyz=[xyz for _, _, xyz in curves])


def load_panel(run, t):
    """Redraw a saved snapshot without repeating the evolution or line integration."""
    row = next(r for r in run['records'] if r['t'] == t)
    folder = run_dir(Parameters(**run['parameters']))
    with np.load(folder / slice_name(t), allow_pickle=False) as f:
        spline = RectBivariateSpline(f['x'], f['y'], f['ell'])
        curves = list(zip('CB', f['targets'].tolist(), f['xyz']))
    windows = {name: (w['x'], w['y']) for name, w in row['windows'].items()}
    return dict(t=t, ell_s=row['ell_s'], windows=windows, curves=curves,
                window_diagnostics=row['windows'], spline=spline)


def compute(p, folder):
    solver = Solver(p)
    rows = []
    for t, g, k, rms in solver.samples(refine=p.n == GRID):
        field = FieldSlice(solver.x, g[..., :, 2])
        windows = field.transport(g, k)
        row = dict(t=t, ell_s=field.saddle, bz_0=field.fxy(0., 0.), r_min=None, dz=None,
                   ham_rms=rms, max_speed_squared=max(v['speed_squared'] for v in windows.values()),
                   max_iuF_abs=max(v['iuF_max_abs'] for v in windows.values()), windows=windows)
        snapshot = p.eps == EPS and t in TIMES
        if snapshot or (p.n == GRID and abs(field.saddle-C) >= 1.5e-5):
            line = field.line('C')
            xyz = line[2]
            row.update(r_min=float(np.hypot(xyz[:, 0], xyz[:, 1]).min()), dz=float(xyz[-1, 2]))
            if snapshot:
                save_slice(folder, t, solver.x, g, k, field, [line, field.line('B')])
        rows.append(row)
    return dict(parameters=asdict(p), dx=float(solver.dx), w_max=solver.w_max, eps=p.eps,
                t_c=crossing_time(rows), records=rows)


def get_run(p=Parameters(), recompute=False):
    folder = run_dir(p)
    fingerprint_now = fingerprint(p)
    report = folder / 'diagnostics.json'
    if not recompute and report.exists():
        run = json.loads(report.read_text())
        if (run.get('fingerprint') == fingerprint_now and
                (p.eps != EPS or all((folder / slice_name(t)).exists() for t in TIMES))):
            print(f'Reusing {folder.name}', flush=True)
            return run
    print(f'Evolving {folder.name}', flush=True)
    folder.mkdir(exist_ok=True)
    # Write the manifest last. A failed evolution cannot mark partial data as complete.
    with TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging)
        run = compute(p, tmp)
        run['fingerprint'] = fingerprint_now
        (tmp / report.name).write_text(json.dumps(run, allow_nan=False, indent=2))
        for path in tmp.glob('*.npz'):
            path.replace(folder / path.name)
        (tmp / report.name).replace(report)
    return run


def write_series(runs, dest):
    """Small, readable output sufficient for Fig. 2 and the constraints in Sec. IV."""
    with dest.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['epsilon', *COLUMNS])
        for run in runs:
            for row in run['records']:
                writer.writerow([run['eps'], *(row[k] for k in COLUMNS)])


def read_series(source):
    grouped = {eps: [] for eps in TWISTS}
    with source.open(newline='') as stream:
        for row in csv.DictReader(stream):
            grouped[float(row['epsilon'])].append({k: float(row[k]) if row[k] else None for k in COLUMNS})
    return [dict(eps=eps, t_c=crossing_time(rows), records=rows) for eps, rows in grouped.items()]
