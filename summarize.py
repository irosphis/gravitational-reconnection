#!/usr/bin/env python3
"""Summarize the paper runs without recomputing curvature or field lines."""
import argparse
import json

import numpy as np
from pathlib import Path

from numerics.adm import EPS, TWISTS, TIMES, DT, Parameters
from numerics.fields import C, Y
from numerics.runs import crossing_time, get_run, read_series, run_dir, slice_name

HERE = Path(__file__).resolve().parent


def statistics(run):
    rows = run['records']
    peak = max(rows, key=lambda row: row['ham_rms'])
    return dict(epsilon=run['eps'], samples=len(rows), t_c=run['t_c'],
                max_ham_rms=peak['ham_rms'], t_max_ham=peak['t'],
                max_speed_squared=max(row['max_speed_squared'] for row in rows),
                max_iuF_abs=max(row['max_iuF_abs'] for row in rows))


def report(runs):
    values = [statistics(r) for r in runs]
    print('epsilon   samples      t_c       max RMS     max speed^2    max |i_u F|')
    for row in values:
        print(f"{row['epsilon']:6.2f} {row['samples']:8} {row['t_c']:12.7f}"
              f" {row['max_ham_rms']:12.6g} {row['max_speed_squared']:12.6g}"
              f" {row['max_iuF_abs']:14.4g}")
    return values


def endpoints(run):
    folder = run_dir(Parameters(**run['parameters']))
    offsets = []
    for t in TIMES:
        with np.load(folder/slice_name(t)) as panel:
            dz = {f'{src}-{dst}': float(xyz[-1, 2])
                  for src, dst, xyz in zip('CB', panel['targets'], panel['xyz'])}
        offsets.append(dict(time=t, end_minus_target_reference_z=dz,
                            max_abs=max(abs(value) for value in dz.values())))
    return offsets


def grid_stats(run):
    rows = {r['t']: r for r in run['records']}
    snaps = [rows[t] for t in TIMES]
    pairs = ['、'.join(sorted('–'.join(sorted(k.split('-'))) for k in row['end_minus_target_reference_z']))
             for row in endpoints(run)]
    return dict(connection_pairs=pairs, N=run['parameters']['n'], dx=run['dx'], w_max=run['w_max'],
                Hamiltonian_RMS_r09_t009=rows[TIMES[-1]]['ham_rms'],
                ell_s_t009=rows[TIMES[-1]]['ell_s'],
                ell_s_t0036=rows[TIMES[1]]['ell_s'], ell_s_t0039=rows[TIMES[2]]['ell_s'],
                window_speed_squared_max_four_frames=max(r['max_speed_squared'] for r in snaps),
                iuF_max_abs_four_frames=max(r['max_iuF_abs'] for r in snaps))


def summarize(runs, coarse=()):
    primary = next(r for r in runs if r['eps'] == EPS)
    regular = [r for r in primary['records'] if abs(r['t']/DT-round(r['t']/DT)) < 1e-9]
    # Keep the original regular-step diagnostics separate from the refined series.
    checks = dict(sample_count=len(regular), t_min=regular[0]['t'], t_max=regular[-1]['t'],
                  max_speed_squared=max(r['max_speed_squared'] for r in regular),
                  max_iuF_abs=max(r['max_iuF_abs'] for r in regular),
                  records=[dict(time=r['t'], windows=r['windows']) for r in regular])
    checks['max_u_norm'] = checks['max_speed_squared']-1
    p = Parameters(**primary['parameters'])
    pars = dict(kappa=p.kappa, H=p.H, epsilon=p.eps, a0=p.a0, R=p.radius,
                T=regular[-1]['t'], dt=DT, c=C, window_y_abs=Y)
    summary = dict(parameters=pars, runs=report(runs),
                   initial_sigma_model='-phi**2/2+w',
                   elliptic_coefficient='(eps**2/4)*exp(2*phi+phi**2)*[d_x(x*chi)]**2',
                   four_frames_window_offsets=endpoints(primary),
                   grids=[grid_stats(r) for r in (*coarse, primary)],
                   crossing_time_linear_interpolation=crossing_time(regular),
                   N241_all_saved_window_checks=checks)
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published', action='store_true', help='use only the committed CSV')
    args = parser.parse_args()
    if args.published:
        report(read_series(HERE / 'results/diagnostics.csv'))
    else:
        runs = [get_run(Parameters(eps=e)) for e in TWISTS]
        coarse = [get_run(p) for p in (Parameters(81), Parameters(161))
                  if (run_dir(p) / 'diagnostics.json').exists()]
        summarize(runs, coarse)
