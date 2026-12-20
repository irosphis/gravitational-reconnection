# Gravitational reconnection in vacuum

Numerical code and animation for *Gravitational Freezing and Reconnection in Vacuum Spacetimes with Killing Symmetry* by Xuwei Zhang, Muhammad Ahmad, and Xiaofeng Yang.

[Watch the GIF](https://raw.githubusercontent.com/irosphis/gravitational-reconnection/v1.1.0/media/figure1.gif) · [Download the MP4](https://raw.githubusercontent.com/irosphis/gravitational-reconnection/v1.1.0/media/figure1.mp4) · [Inspect the frame data](media/figure1.csv)

![Figure 1. The blue line from C changes its projected endpoint from A to D. The brown line from B changes from D to A.](media/figure1.gif)

Follow the colored squares at the ends of the two lines. The black dots mark the four reference points in the plane $z=0$. Each square lies on the vertical line through one of these points. As the Killing norm at the saddle rises through $c=1.006$, the blue line switches from A to D and the brown line from D to A.

The animation uses 391 numerical time slices. Playback slows by a factor of ten from $t=0.036$ to $t=0.039$. The time at the top of the frame is the simulation time. Use the MP4 to pause or step through the exchange.

## Reproduce the paper

Use Python 3.12 or later. We tested the release on Linux with Python 3.13, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2 and imageio-ffmpeg 0.8.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --jobs 3 --check
```

This command evolves each of the three twist amplitudes once. It writes the two figures to `figures/`, the time series to `output/diagnostics.csv` and numerical checks to `summary.json`. The default is one worker. Use `--zh` for additional Chinese figures with a CJK font installed.

The `--check` option compares all 129 samples with the [published diagnostics](results/diagnostics.csv). It also integrates all three coordinates in Eq. (32) from C and B until the projection returns to $|y|=0.7$. This independent check uses the metric and chooses the endpoints without consulting the saddle value. It recovers C to A and B to D on the first two slices, then C to D and B to A.

### Inspect the published results without running the solver

```bash
python summarize.py --published
python plot_scaling_numeric.py --published
```

The CSV contains 43 times per amplitude. The maxima of the root mean square Hamiltonian constraint residual on $r<0.9$ are

| Twist amplitude | Maximum residual | Crossing time |
| ---: | ---: | ---: |
| 0.05 | 0.00153 | 0.03750 |
| 0.10 | 0.00360 | 0.03752 |
| 0.15 | 0.00764 | 0.03755 |

The largest value across the runs is below $8\times10^{-3}$. Each row includes the saddle value `ell_s`, the axial field component `bz_0` ($\mathcal F_{xy}$ at the saddle), the closest projected distance `r_min`, the displacement `dz` from C, and the constraint residual `ham_rms`. The last two columns give the maximum squared speed and maximum absolute component of $u^\mu\mathcal F_{\mu\nu}$ over the four reference points. Figure 2 uses the measured saddle values in Eqs. (35) and (37) and adds the initial displacement to the latter estimate.

### What gets reused

[`numerics/adm.py`](numerics/adm.py) solves the initial constraint and advances the metric and extrinsic curvature with midpoint RK2. It computes the Hamiltonian residual from the same Ricci tensor used in the evolution. [`numerics/fields.py`](numerics/fields.py) interpolates the metric, checks ideal transport, and integrates the field lines.

The calculation uses a $241\times241$ grid. Regular steps of 0.003 run from 0 to 0.09. Near the crossing, auxiliary integrations starting at 0.033, 0.036 and 0.039 give four extra samples per interval at steps of 0.0006. These do not change the regular trajectory. Figures 1 and 2 use the same run at $\epsilon=0.10$.

[`numerics/runs.py`](numerics/runs.py) stores diagnostics under `numerics/N*/`. Only the four Figure 1 times require full metric snapshots and both traced curves. Repeating a command reuses matching data. Changes to the numerical modules, parameters, NumPy or SciPy invalidate the cache. Pass `--recompute` to the evolution or plotting commands to replace cached values. The reference files in `results/` and `media/` are never overwritten by these commands.

Individual entry points remain available.

```bash
python numerics/evolve_t0.py 241 --epsilon 0.10
python plot_forward_numeric.py 241
python plot_scaling_numeric.py
python checks/check_fig1.py
```

### Animation

```bash
python animate_forward_numeric.py --workers 4
```

The movie uses the same solver, with its own sequence of 391 slices. The time step is 0.00030 outside the slow interval and 0.00003 inside it. Each frame comes from a numerical slice. On the first run the program caches the Killing norm, projected endpoints and traced curves in `animation/frames/`. Later runs can change the language or drawing style without evolving the spacetime again. Pass `--recompute` to rebuild the frames.

The GIF, MP4, and per-frame CSV go to `animation/`. Use `--lang zh` for Chinese labels and `--workers 1` to reduce memory use. The encoder uses FFmpeg with libx264 or the executable supplied by imageio-ffmpeg. In the CSV, `from_C` and `from_B` give the projected endpoints and `dz_C` and `dz_B` give the axial displacements.

### Additional checks

```bash
python -m unittest discover -s checks -v
python numerics/evolve_t0.py 81
python numerics/evolve_t0.py 161
python summarize.py
```

The tests use small grids and the published CSV. The last command includes available coarser grids in `summary.json`, along with the 31 regular times of the finest grid and the peak residuals across the full refined series.
