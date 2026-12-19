# Gravitational reconnection in vacuum

Numerical code and animation for *Gravitational Freezing and Reconnection in Vacuum Spacetimes with Killing Symmetry* by Xuwei Zhang, Muhammad Ahmad, and Xiaofeng Yang.

[Watch the GIF](https://raw.githubusercontent.com/irosphis/gravitational-reconnection/v1.0.0/media/figure1.gif) · [Download the MP4](https://raw.githubusercontent.com/irosphis/gravitational-reconnection/v1.0.0/media/figure1.mp4) · [Inspect the frame data](media/figure1.csv)

![Figure 1. The blue line from C changes its projected endpoint from A to D. The brown line from B changes from D to A.](media/figure1.gif)

Follow the colored squares at the ends of the two lines. The black dots mark the four reference points in the plane $z=0$. Each square lies on the vertical line through one of these points. As the Killing norm at the saddle rises through $c=1.006$, the blue line switches from A to D and the brown line from D to A.

The animation uses 391 numerical time slices. Playback slows by a factor of ten from $t=0.036$ to $t=0.039$. The time at the top of the frame is the simulation time. Use the MP4 to pause or step through the exchange.

## Reproduce the figures

Run the commands from the repository root. The scripts generate the initial data and all required time slices locally. We tested the scripts on Linux with Python 3.13, NumPy 2.5.4, SciPy 1.18.1, Matplotlib 3.11.2, and imageio-ffmpeg 0.8.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Figure 1 and the connection check

```bash
python numerics/evolve_t0.py 241
python plot_forward_numeric.py 241
python checks/check_fig1.py
```

The first command solves the Hamiltonian constraint and evolves the vacuum ADM equations on a $241\times241$ grid. The second draws the snapshots at $t=0$, $0.036$, $0.039$, and $0.09$. The check integrates all three coordinates until the line returns to $|y|=0.7$, then compares the endpoints with the plotting results. It should find C to A and B to D on the first two slices, then C to D and B to A on the last two.

### Figure 2

```bash
python plot_scaling_numeric.py --recompute
```

This script runs its own evolutions with twist amplitudes $0.05$, $0.10$, and $0.15$. The solid curves follow the numerically traced lines. The dashed curves use the saddle values in the local estimates of Eqs. (35) and (37). Omit `--recompute` to redraw the figure from an existing `output/scaling_diagnostics.json`.

Both plotting scripts write English PDF and PNG files to `figures/` on the paper grid. Add `--zh` for Chinese labels if a supported CJK font is installed.

### Animation

```bash
python animate_forward_numeric.py --workers 4
```

The animation runs independently of the static figures. After the initial frame at $t=0$, each frame advances the ADM solution and traces the two lines again. The time step is $0.00030$ outside the slow interval and $0.00003$ inside it. Use `--workers 1` to reduce memory use. The encoder uses FFmpeg with libx264 and falls back to the executable provided by `imageio-ffmpeg` if FFmpeg is absent from the system path.

The new GIF, MP4, and CSV go to `animation/`. The copies in `media/` remain unchanged. In the CSV, `ell_s` is the saddle value, `from_C` and `from_B` identify projected endpoints, and `dz_C` and `dz_B` are the corresponding axial displacements.

### Additional numerical checks

After running the Figure 1 commands, generate the two coarser grids and collect the diagnostics.

```bash
for n in 81 161; do
    python numerics/evolve_t0.py "$n"
    python plot_forward_numeric.py "$n"
done
python summarize.py
```

The resulting `summary.json` includes the Hamiltonian residuals, the estimated crossing time, and the ideal transport checks for the four reference points on all 31 saved slices of the finest grid.
