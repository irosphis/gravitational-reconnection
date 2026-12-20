"""Animate Figure 1. Every frame comes from an ADM step and a new field-line trace."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

import plot_forward_numeric as plot
from numerics.adm import Parameters, Solver
from numerics.fields import C, FieldSlice
from numerics.runs import fingerprint
from scipy.interpolate import RectBivariateSpline

HERE = Path(__file__).resolve().parent
OUT = HERE / 'animation'
FPS = 20
Z_TOP = 1.22  # same axis for every frame, including the large shifts near t_c


def times():
    # Integer multiples of 1e-5. evolve_steps() supplies the initial frame.
    ticks = [*range(30, 3601, 30), *range(3603, 3901, 3), *range(3930, 9001, 30)]
    return [i / 100000 for i in ticks]


def frame(folder, lang, index, t, cache, x=None, metric_z=None):
    path = cache / f'{index:04d}.npz'
    if metric_z is None:
        with np.load(path, allow_pickle=False) as f:
            spline = RectBivariateSpline(f['x'], f['x'], f['ell'])
            data = dict(spline=spline, ell_s=float(spline.ev(0., 0.)),
                        windows=dict(zip('ABCD', f['windows'])),
                        curves=list(zip('CB', f['targets'].tolist(), f['xyz'])))
    else:
        field = FieldSlice(x, metric_z)
        data = field.panel(t)
        np.savez_compressed(path, x=x, ell=field.ell, windows=list(data['windows'].values()),
                            targets=[dst for _, dst, _ in data['curves']],
                            xyz=[xyz for _, _, xyz in data['curves']])
    curves = data['curves']
    ell_s = data['ell_s']
    pairs = 'A–C, B–D' if ell_s < C else 'A–B, C–D'
    xy_error = max(np.linalg.norm(xyz[-1, :2] - data['windows'][dst])
                   for _, dst, xyz in curves)
    drift = max(np.max(np.abs(data['spline'].ev(*xyz[:, :2].T) - C))
                for _, _, xyz in curves)
    z_max = max(np.max(xyz[:, 2]) for _, _, xyz in curves)
    if not (xy_error < 1e-6 and drift < 1e-6 and z_max < Z_TOP):
        raise ValueError(f'Check frame {index} at t={t}: {xy_error=}, {drift=}, {z_max=}')

    plot.set_style(lang)
    fig = plot.plt.figure(figsize=(6, 6), dpi=200, facecolor='white')
    try:
        ax = fig.add_axes([.065, .11, .84, .84], projection='3d', computed_zorder=False)
        plot.draw_panel(ax, data, z_top=Z_TOP)
        fig.text(.5, .96, f'$t = {t:.5f}$     $l_s = {ell_s:.6f}$     ({pairs})',
                 ha='center', va='center', fontsize=12)
        fig.legend(handles=plot.legend_items(lang), loc='lower center',
                   bbox_to_anchor=(.5, .025), ncol=3, frameon=False, fontsize=9.5,
                   handlelength=1.8, columnspacing=1.5)
        fig.savefig(folder/f'{index:04d}.png', pil_kwargs={'compress_level': 2})
    finally:
        plot.plt.close(fig)
    return dict(frame=index, t=t, ell_s=float(ell_s),
                from_C=curves[0][1], from_B=curves[1][1],
                dz_C=curves[0][2][-1, 2], dz_B=curves[1][2][-1, 2],
                z_max=z_max, xy_error=xy_error, level_drift=drift)


def render(folder, lang, workers, recompute):
    timeline = [0., *times()]
    cache = OUT / 'frames'
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / 'complete.txt'
    key = fingerprint(Parameters()) + repr(timeline)
    reuse = (not recompute and manifest.exists() and manifest.read_text() == key
             and all((cache / f'{i:04d}.npz').is_file() for i in range(len(timeline))))
    if reuse:
        print('Reusing animation data', flush=True)
        states = ((t, None, None) for t in timeline)
    else:
        manifest.write_text('')
        solver = Solver()
        states = ((t, solver.x, g[..., :, 2].copy()) for t, g, _ in solver.evolve_steps(timeline[1:]))
    # Keep only a few ADM states in flight, even for long animations.
    pending, rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (t, x, metric_z) in enumerate(states):
            pending.append(pool.submit(frame, folder, lang, i, t, cache, x, metric_z))
            if len(pending) >= 2*workers:
                rows.append(pending.pop(0).result())
            if i % 50 == 0:
                print(f'Frame {i}, t={t:.5f}', flush=True)
        rows.extend(f.result() for f in pending)
    if [r['t'] for r in rows] != timeline:
        raise ValueError('Missing or unordered frames')
    if not reuse:
        manifest.write_text(key)
    return rows


def encode(folder, rows, lang):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    stem = 'reconnection_forward' + ('_en' if lang == 'en' else '')
    src = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-framerate', str(FPS),
           '-i', str(folder/'%04d.png')]
    OUT.mkdir(exist_ok=True)
    subprocess.run(src + ['-c:v', 'libx264', '-threads', '6', '-crf', '14', '-pix_fmt',
                          'yuv420p', '-movflags', '+faststart', str(OUT/f'{stem}.mp4')], check=True)
    # A single palette for the entire movie prevents per-frame colour flicker.
    subprocess.run(src + ['-vf', 'scale=640:-2:flags=lanczos,palettegen',
                          '-frames:v', '1', '-update', '1', str(folder/'palette.png')], check=True)
    subprocess.run(src + ['-i', str(folder/'palette.png'), '-filter_complex',
                          '[0:v]scale=640:-2:flags=lanczos[v];[v][1:v]paletteuse=dither=none',
                          '-loop', '0', str(OUT/f'{stem}.gif')], check=True)
    with (OUT/f'{stem}.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Saved', OUT/stem, 'as MP4, GIF and CSV', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lang', choices=['zh', 'en'], default='en')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--recompute', action='store_true', help='rebuild numerical frames')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        rows = render(folder, args.lang, args.workers, args.recompute)
        encode(folder, rows, args.lang)
