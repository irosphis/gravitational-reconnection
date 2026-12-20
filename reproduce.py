#!/usr/bin/env python3
"""Generate both figures and the diagnostics from one run per twist amplitude."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from numerics.adm import EPS, TWISTS, Parameters
from numerics.runs import COLUMNS, get_run, read_series
from summarize import summarize


def compare(runs, reference):
    """Catch changes in trajectories, residuals and line integration."""
    for run, expected in zip(runs, reference, strict=True):
        if run['eps'] != expected['eps']:
            raise ValueError('Twist amplitude mismatch')
        for key in COLUMNS:
            def values(series):
                return [row[key] for row in series['records']]
            np.testing.assert_allclose(values(run), values(expected), rtol=1e-7, atol=1e-11,
                                       err_msg=f"epsilon={run['eps']}, {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=1,
                        help='number of simultaneous runs')
    parser.add_argument('--zh', action='store_true', help='also draw the Chinese figures')
    parser.add_argument('--recompute', action='store_true', help='ignore the numerical caches')
    parser.add_argument('--check', action='store_true', help='check the CSV and integrate Eq. (32) independently')
    args = parser.parse_args()
    params = [Parameters(eps=e) for e in TWISTS]
    solve = partial(get_run, recompute=args.recompute)
    if args.jobs == 1:
        runs = list(map(solve, params))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = list(pool.map(solve, params))

    import plot_forward_numeric
    import plot_scaling_numeric
    plot_forward_numeric.draw(next(r for r in runs if r['eps'] == EPS), args.zh)
    plot_scaling_numeric.draw(runs, args.zh)
    summarize(runs)
    if args.check:
        from checks.check_fig1 import main as check_lines
        source = Path(__file__).resolve().parent / 'results/diagnostics.csv'
        compare(runs, read_series(source))
        print('All time series match the published CSV.')
        check_lines()


if __name__ == '__main__':
    main()
