"""Compute or reuse one ADM trajectory and the corresponding diagnostics."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from numerics.adm import EPS, GRID, TWISTS, Parameters
from numerics.runs import get_run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=int, nargs='?', default=GRID)
    parser.add_argument('--epsilon', type=float, choices=TWISTS, default=EPS)
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    run = get_run(Parameters(args.grid, args.epsilon), args.recompute)
    maximum = max(r['ham_rms'] for r in run['records'])
    print(f"t_c = {run['t_c']:.7f}, maximum Hamiltonian RMS = {maximum:.6g}")
