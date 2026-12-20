#!/usr/bin/env python3
"""Trace both field lines and draw the four snapshots in Figure 1."""
import argparse
from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from numerics.adm import GRID, TIMES, Parameters
from numerics.fields import C
from numerics.runs import get_run, load_panel
from plot_fonts import preferred_en_font, preferred_zh_font

HERE = Path(__file__).resolve().parent


def plot_3d_field_lines(ax, curves, pre_critical, colors):
    """Plot smooth 3D curves in exact back-to-front order with narrow white crossing gaps."""
    if pre_critical:
        xyz_ca = curves[0][2]
        xyz_bd = curves[1][2]
        mid = len(xyz_bd) // 2
        ax.plot(xyz_ca[:, 0], xyz_ca[:, 1], xyz_ca[:, 2],
                color=colors[0], lw=2.2, solid_capstyle='round', zorder=10.1)

        ax.plot(xyz_bd[:mid + 2, 0], xyz_bd[:mid + 2, 1], xyz_bd[:mid + 2, 2],
                color=colors[1], lw=2.2, solid_capstyle='round', zorder=10.2)

        ax.plot(xyz_bd[mid + 8:, 0], xyz_bd[mid + 8:, 1], xyz_bd[mid + 8:, 2],
                color='white', lw=3.8, solid_capstyle='butt', zorder=10.4)
        ax.plot(xyz_bd[mid:, 0], xyz_bd[mid:, 1], xyz_bd[mid:, 2],
                color=colors[1], lw=2.2, solid_capstyle='round', zorder=10.5)
    else:
        xyz_cd = curves[0][2]
        xyz_ba = curves[1][2]
        ax.plot(xyz_ba[:, 0], xyz_ba[:, 1], xyz_ba[:, 2],
                color=colors[1], lw=2.2, solid_capstyle='round', zorder=10.1)

        ax.plot(xyz_cd[:, 0], xyz_cd[:, 1], xyz_cd[:, 2],
                color='white', lw=3.8, solid_capstyle='round', zorder=10.4)
        ax.plot(xyz_cd[:, 0], xyz_cd[:, 1], xyz_cd[:, 2],
                color=colors[0], lw=2.2, solid_capstyle='round', zorder=10.5)


ELEV, AZIM = 24, -64
Z_FLOOR = -0.28
Z_TOP = 0.72
XY_LIM = 0.84

# Lines from C and B, respectively.
COLORS = ['#18456b', '#8f4314']

LABEL_OFFSETS = {
    'A': (-0.085,  0.045, 0.02),
    'B': ( 0.055,  0.055, 0.06),
    'C': (-0.055, -0.055, 0.06),
    'D': ( 0.085, -0.045, 0.02),
}

gx_grid = np.linspace(-0.82, 0.82, 241)
gy_grid = np.linspace(-0.82, 0.82, 241)
GXX, GYY = np.meshgrid(gx_grid, gy_grid, indexing='xy')
R_GRID = np.hypot(GXX, GYY)


def set_style(lang):
    is_en = (lang == 'en')
    font_name = preferred_en_font if is_en else preferred_zh_font
    plt.rcParams.update({
        'font.family': font_name,
        'font.size': 9.5,
        'text.color': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'axes.edgecolor': 'black',
        'axes.unicode_minus': False,
        'axes.linewidth': 0.65,
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
    })


def legend_items(lang):
    is_en = lang == "en"
    if is_en:
        legend_labels = [
            'Field line (from $C$)',
            'Field line (from $B$)',
            '$xy$ projection',
            'Reference point ($z=0$)',
            'Endpoint',
            'Separatrix $l=l_s$',
            'Saddle',
        ]
    else:
        legend_labels = [
            '场线（自 $C$）',
            '场线（自 $B$）',
            '底面 $xy$ 投影',
            '参考点 ($z=0$)',
            '场线落点',
            '分界线 $l=l_s$',
            '鞍点',
        ]

    return [
        Line2D([0], [0], color=COLORS[0], lw=2.2, label=legend_labels[0]),
        Line2D([0], [0], color=COLORS[1], lw=2.2, label=legend_labels[1]),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='black', markersize=5.0, label=legend_labels[3]),
        Line2D([0], [0], marker='s', color='none', markerfacecolor=COLORS[0], markeredgecolor='black', markeredgewidth=0.45, markersize=5.2, label=legend_labels[4]),
        Line2D([0], [0], color='black', lw=0.75, ls='--', label=legend_labels[5]),
        Line2D([0], [0], marker='+', color='#9e1f1f', ls='none', markersize=6.2, markeredgewidth=1.0, label=legend_labels[6]),
    ]


def draw_panel(ax, data, z_top=Z_TOP):
    """One Figure 1 panel. Movies use the identical camera and plot artists."""
    ax.set_facecolor('white')

    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_proj_type('ortho')
    ax.set_xlim(-XY_LIM, XY_LIM)
    ax.set_ylim(-XY_LIM, XY_LIM)
    ax.set_zlim(Z_FLOOR, z_top)
    # Keep the paper's relative coordinate scale when a movie needs more z range.
    ax.set_box_aspect((1.55, 1.55, 1.08 * (z_top - Z_FLOOR) / (Z_TOP - Z_FLOOR)))

    # Disable the built-in grid behind the projection.
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor('black')
        axis.pane.set_linewidth(0.55)

    # Draw restrained grid lines ONLY on the two vertical back walls (x = -XY_LIM and y = +XY_LIM)
    grid_col = (0.0, 0.0, 0.0, 0.13)
    z_ticks = [i / 5 for i in range(int(z_top * 5) + 1)]
    for zt in z_ticks:
        ax.plot([-XY_LIM, -XY_LIM], [-XY_LIM, XY_LIM], [zt, zt], color=grid_col, lw=0.45, zorder=1)
        ax.plot([-XY_LIM, XY_LIM], [XY_LIM, XY_LIM], [zt, zt], color=grid_col, lw=0.45, zorder=1)
    for xy_t in [-0.6, -0.3, 0.0, 0.3, 0.6]:
        ax.plot([-XY_LIM, -XY_LIM], [xy_t, xy_t], [Z_FLOOR, z_top], color=grid_col, lw=0.45, zorder=1)
        ax.plot([xy_t, xy_t], [XY_LIM, XY_LIM], [Z_FLOOR, z_top], color=grid_col, lw=0.45, zorder=1)

    # Equal-l level contours and instantaneous separatrix l = l_s(t) on white bottom plane
    ZZ = data['spline'](gx_grid, gy_grid).T
    bg_levels = [0.85, 0.92, 0.97, 1.04, 1.09, 1.16]
    ax.contour(
        gx_grid, gy_grid, ZZ, levels=bg_levels, zdir='z', offset=Z_FLOOR,
        colors=[(0.0, 0.0, 0.0, 0.22)], linewidths=0.48, linestyles='solid', zorder=2,
    )
    ZZ_sep = np.ma.masked_where(R_GRID < 0.050, ZZ)
    ax.contour(
        gx_grid, gy_grid, ZZ_sep, levels=[data['ell_s']], zdir='z', offset=Z_FLOOR,
        colors='black', linewidths=0.70, linestyles=[(0, (3.5, 3.0))], zorder=3,
    )
    ax.scatter([0.0], [0.0], [Z_FLOOR], marker='+', color='#9e1f1f', s=20, linewidths=1.0, depthshade=False, zorder=5)

    # Direct xy projections of the two field lines on z = Z_FLOOR (thin dashed lines in same colors)
    for i, (src, dst, xyz) in enumerate(data['curves']):
        ax.plot(
            xyz[:, 0], xyz[:, 1], np.full(len(xyz), Z_FLOOR),
            color=COLORS[i], lw=1.15, ls='-', alpha=0.88, solid_capstyle='round', zorder=4,
        )

    landing_z = {dst: float(xyz[-1, 2]) for _, dst, xyz in data['curves']}
    landing_color = {dst: COLORS[i] for i, (_, dst, _) in enumerate(data['curves'])}

    # Vertical drop-lines to bottom plane and target axial-shift segments
    for name, (wx, wy) in data['windows'].items():
        ax.plot([wx, wx], [wy, wy], [Z_FLOOR, 0.0], color='black', lw=0.55, ls=':', zorder=3)
        if name in landing_z:
            ez = landing_z[name]
            ax.plot([wx, wx], [wy, wy], [0.0, ez], color=landing_color[name], lw=0.95, ls='--', zorder=8)

    plot_3d_field_lines(ax, data['curves'], pre_critical=(data['ell_s'] < C), colors=COLORS)

    # Reference points at z = 0, labels in pure black, and landing squares
    for name, (wx, wy) in data['windows'].items():
        ax.scatter([wx], [wy], [0.0], color='black', s=20, depthshade=False, zorder=20)
        ox, oy, oz = LABEL_OFFSETS[name]
        ax.text(wx + ox, wy + oy, oz, name, fontsize=9.5, ha='center', va='center', color='black', zorder=22)

    for i, (src, dst, xyz) in enumerate(data['curves']):
        ex, ey, ez = xyz[-1]
        ax.scatter(
            [ex], [ey], [ez], marker='s', s=23, facecolor=COLORS[i],
            edgecolor='black', linewidth=0.45, depthshade=False, zorder=21,
        )

    ax.set_xticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax.set_yticks([-0.6, -0.3, 0.0, 0.3, 0.6])
    ax.set_zticks(z_ticks)
    ax.tick_params(axis='x', labelsize=7.8, pad=-2, colors='black')
    ax.tick_params(axis='y', labelsize=7.8, pad=-2, colors='black')
    ax.tick_params(axis='z', labelsize=7.8, pad=0, colors='black')
    ax.set_xlabel('$x$', labelpad=-4, fontsize=9.5, color='black')
    ax.set_ylabel('$y$', labelpad=-4, fontsize=9.5, color='black')
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel('$z$', labelpad=-2, fontsize=9.5, color='black')


def render_figure(all_data, out, grid, lang='en'):
    set_style(lang)
    is_en = lang == 'en'
    suffix = '_en' if is_en else ''
    fig = plt.figure(figsize=(10.8, 9.3), dpi=200, facecolor='white')

    for idx, data in enumerate(all_data):
        row, col = divmod(idx, 2)
        left = 0.035 + col * 0.485
        bottom = 0.520 - row * 0.460
        ax = fig.add_axes([left, bottom, 0.44, 0.395], projection='3d', computed_zorder=False)
        draw_panel(ax, data)

        relation = '<' if data['ell_s'] < C else '>' if data['ell_s'] > C else '='
        pairs = sorted('–'.join(sorted((src, dst))) for src, dst, _ in data['curves'])
        pair_txt = (', ' if is_en else '、').join(pairs)
        fig.text(
            left + 0.22, bottom + 0.402,
            f'({"abcd"[idx]}) $t = {data["t"]:g}$    $l_s {relation} c$   ({pair_txt})',
            ha='center', va='bottom', fontsize=10.2, color='black',
        )

    legend_handles = legend_items(lang)
    fig.legend(
        handles=legend_handles, loc='lower center', bbox_to_anchor=(0.5, 0.015),
        ncol=6, frameon=False, fontsize=8.8, handlelength=1.8, columnspacing=1.35,
    )

    stem = f'reconnection_forward_4panel{suffix}'
    fig.savefig(out / f'{stem}.png', dpi=220, bbox_inches='tight', pad_inches=0.06)
    fig.savefig(out / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.06)
    if grid == GRID:
        (HERE / 'figures').mkdir(exist_ok=True)
        for ext in ('pdf', 'png'):
            shutil.copy2(out / f'{stem}.{ext}', HERE / f'figures/{stem}.{ext}')
    plt.close(fig)


def draw(run, zh=False):
    grid = run['parameters']['n']
    out = HERE / ('output' if grid == GRID else f'output_N{grid}')
    out.mkdir(exist_ok=True)
    all_data = [load_panel(run, t) for t in TIMES]
    if zh:
        render_figure(all_data, out, grid, lang='zh')
    render_figure(all_data, out, grid)

    log = []
    for data in all_data:
        pair = 'A–C、B–D' if data['ell_s'] < C else 'A–B、C–D'
        log.append({
            'time': float(data['t']),
            'ell_s': float(data['ell_s']),
            'pair': pair,
            'window_diagnostics': data['window_diagnostics'],
            'markers_z': {lab: 0.0 for lab in data['windows']},
            'end_z': {f'{s}-{d}': float(xyz[-1, 2]) for s, d, xyz in data['curves']},
            'xy_endpoint_error': {
                f'{s}-{d}': float(np.linalg.norm(xyz[-1, :2] - np.array(data['windows'][d])))
                for s, d, xyz in data['curves']
            },
            'level_drift_max': {
                f'{s}-{d}': float(np.max(np.abs(data['spline'].ev(xyz[:, 0], xyz[:, 1]) - C)))
                for s, d, xyz in data['curves']
            },
            'min_transverse_distance_from_center': min(
                float(np.hypot(xyz[:, 0], xyz[:, 1]).min()) for _, _, xyz in data['curves']
            ),
        })

    (out / 'figure_diagnostics.json').write_text(
        json.dumps(
            {
                'grid_N': grid,
                'initial_sigma_model': '-phi**2/2+w',
                'c': C,
                'times': TIMES,
                'source_windows': ['C', 'B'],
                'frame_data': log,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print('Saved Figure 1 in', out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=int, nargs='?', default=GRID, help='grid size (default 241)')
    parser.add_argument('--zh', action='store_true', help='also draw the Chinese version')
    parser.add_argument('--recompute', action='store_true')
    args = parser.parse_args()
    draw(get_run(Parameters(n=args.grid), args.recompute), args.zh)
