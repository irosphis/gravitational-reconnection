"""Check the connections in Fig. 1 from its four saved metric slices.

Run with Python 3, NumPy and SciPy. The field-line integrator uses neither
the saddle value nor a designated target. The original plotting diagnostics
are read only after tracing. No evolution or plot files are changed.
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

PROJECT = Path(__file__).resolve().parents[1]
LABEL = 1.006
Y_EDGE = 0.7
TIMES = (0.0, 0.036, 0.039, 0.090)


def trace_slice(time):
    path = PROJECT / "numerics" / "N241" / f"slice_{time:+.3f}.npz"
    with np.load(path) as data:
        x, y, metric = data["x"], data["y"], data["metric"]

    # Differentiate the splines of the potential.
    norm = np.sqrt(metric[..., 2, 2])
    ell = RectBivariateSpline(x, y, norm)
    ax = RectBivariateSpline(x, y, metric[..., 0, 2] / norm)
    ay = RectBivariateSpline(x, y, metric[..., 1, 2] / norm)
    windows = {}
    for name in "ABCD":
        y0 = Y_EDGE if name in "AB" else -Y_EDGE
        interval = (-1, 0) if name in "AC" else (0, 1)
        x0 = brentq(lambda u: float(ell.ev(u, y0)) - LABEL, *interval)
        windows[name] = np.array([x0, y0])

    def tangent(s, xyz):
        u, v, _ = xyz
        return [
            float(ell.ev(u, v, dy=1)),
            -float(ell.ev(u, v, dx=1)),
            float(ay.ev(u, v, dx=1) - ax.ev(u, v, dy=1)),
        ]

    # The initial crossing points inward. Stop at the first outward crossing.
    def leave_strip(s, xyz):
        return abs(xyz[1]) - Y_EDGE

    leave_strip.terminal = True
    leave_strip.direction = 1
    for source in ("C", "B"):
        solution = solve_ivp(
            tangent, (0, 40), [*windows[source], 0.0], events=leave_strip,
            method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.025,
        )
        if solution.status != 1 or solution.t[-1] <= 0:
            raise RuntimeError(f"No return for {source} at t={time}.")
        end = solution.y[:, -1]
        errors = {k: np.linalg.norm(p - end[:2]) for k, p in windows.items()}
        target = min(errors, key=errors.get)
        if target == source or errors[target] > 1e-7:
            raise RuntimeError(f"Unmatched endpoint for {source} at t={time}.")
        yield time, f"{source}-{target}", end[2], errors[target]


def main():
    results = [row for time in TIMES for row in trace_slice(time)]
    data = json.loads((PROJECT / "output/figure_diagnostics.json").read_text())
    frames = {row["time"]: row for row in data["frame_data"]}
    print("    t   pair   delta_z  xy error")
    for time, pair, dz, error in results:
        print(f"{time:5.3f}    {pair}     {dz:.3f}   {error:.1e}")
        plotted = frames[time]["end_z"]
        if pair not in plotted or abs(dz - plotted[pair]) > 1e-6:
            raise RuntimeError(f"Mismatch with Fig. 1 at t={time} for {pair}.")
    print("All eight trajectories match the saved Fig. 1 diagnostics.")


if __name__ == "__main__":
    main()
