#!/usr/bin/env python3
"""Compute and plot the minimum distance and axial displacement in Figure 2."""
from pathlib import Path
import json
import shutil
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from numerics.adm import DT, STEPS, GRID, TIMES, TWISTS, Parameters
from numerics.fields import C as C_LABEL
from numerics.runs import get_run, read_series, write_series
from plot_fonts import preferred_en_font, preferred_zh_font

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
FIGDIR = HERE / 'figures'
T_END = STEPS * DT
KAPPA = Parameters().kappa


def render_scaling_figure(runs, lang='en'):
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
        'axes.linewidth': 0.7,
        'mathtext.fontset': 'stix',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
    })

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.2, 5.6), dpi=220, sharex=True,
        gridspec_kw={'height_ratios': [1.0, 1.32], 'hspace': 0.10},
    )

    # Colors for the three twist amplitudes.
    styles = {
        0.05: {'color': '#3a6b8c', 'lw': 1.35, 'marker': 'v'},
        0.10: {'color': '#18456b', 'lw': 1.75, 'marker': 'o'},
        0.15: {'color': '#8f4314', 'lw': 1.55, 'marker': 's'},
    }

    run_010 = next(r for r in runs if abs(r['eps'] - 0.10) < 1e-6)
    tc_ref = run_010['t_c']

    # --- Panel (a): Transverse closest approach r_min(t) ---
    pts = [p for p in run_010['records'] if p['r_min'] is not None]
    # The zero at t_c is a limiting point, not a sampled value.
    for before in (True, False):
        branch = [p for p in pts if (p['t'] < tc_ref) == before]
        if not before:
            branch.reverse()
        ax1.plot([p['t'] for p in branch] + [tc_ref],
                 [p['r_min'] for p in branch] + [0.0],
                 color=styles[0.10]['color'], lw=1.7, zorder=4)
    snap_pts = [p for p in pts if p['t'] in TIMES]
    ax1.scatter([p['t'] for p in snap_pts], [p['r_min'] for p in snap_pts],
                facecolor='white', edgecolor='black', s=26, linewidth=0.9, zorder=6)

    # Analytical hyperbolic saddle approximation r_min = sqrt(2|c - l_s|/kappa)
    t_dense = np.linspace(0.0, T_END, 500)
    ell_s_interp = np.interp(t_dense, [p['t'] for p in run_010['records']], [p['ell_s'] for p in run_010['records']])
    r_analytic = np.sqrt(2.0 * np.abs(C_LABEL - ell_s_interp) / KAPPA)
    ax1.plot(t_dense, r_analytic, color='black', lw=0.80, ls=(0, (4, 3)), zorder=5)

    ax1.axvline(tc_ref, color='black', lw=0.75, ls=':', zorder=2)
    ax1.set_ylim(0.0, 0.152)
    ax1.set_xlim(-0.0022, T_END + 0.0022)
    ax1.set_yticks([0.0, 0.04, 0.08, 0.12])
    ax1.tick_params(direction='in', top=True, right=True, labelsize=8.5)

    if is_en:
        ax1.set_ylabel(r'$r_{\min}$', fontsize=10)
        ax1.text(0.0025, 0.132, '(a)', fontsize=9.8, color='black')
        ax1.text(0.0185, 0.128, 'A–C, B–D\n($l_s < c$)', ha='center', va='top', fontsize=8.3, color='black')
        ax1.text(0.064, 0.128, 'A–B, C–D\n($l_s > c$)', ha='center', va='top', fontsize=8.3, color='black')
        leg1 = [
            Line2D([0], [0], color='#18456b', lw=1.7, label=r'ADM ($\epsilon=0.10$)'),
            Line2D([0], [0], color='black', lw=0.80, ls='--', label=r'$\sqrt{2|c-l_s|/\kappa}$'),
            Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='black', markersize=4.8, label='Fig. 1 slices'),
        ]
    else:
        ax1.set_ylabel(r'$r_{\min}$', fontsize=10)
        ax1.text(0.0025, 0.132, '(a)', fontsize=9.8, color='black')
        ax1.text(0.0185, 0.128, 'A–C、B–D\n($l_s < c$)', ha='center', va='top', fontsize=8.3, color='black')
        ax1.text(0.064, 0.128, 'A–B、C–D\n($l_s > c$)', ha='center', va='top', fontsize=8.3, color='black')
        leg1 = [
            Line2D([0], [0], color='#18456b', lw=1.7, label=r'ADM 数值 ($\epsilon=0.10$)'),
            Line2D([0], [0], color='black', lw=0.80, ls='--', label=r'$\sqrt{2|c-l_s|/\kappa}$'),
            Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='black', markersize=4.8, label='图 1 切片时刻'),
        ]
    ax1.legend(handles=leg1, loc='lower right', frameon=False, fontsize=7.8, handlelength=1.7, labelspacing=0.25)

    # --- Panel (b): Axial shift Delta z(t) for eps = 0.05, 0.10, 0.15 ---
    for r in reversed(runs):
        ep = r['eps']
        st = styles[ep]
        pts = [p for p in r['records'] if p['dz'] is not None]
        pre = [p for p in pts if p['t'] < r['t_c']]
        post = [p for p in pts if p['t'] > r['t_c']]

        ax2.plot([p['t'] for p in pre], [p['dz'] for p in pre], color=st['color'], lw=st['lw'], zorder=4)
        ax2.plot([p['t'] for p in post], [p['dz'] for p in post], color=st['color'], lw=st['lw'], zorder=4)

        # Analytical logarithmic estimate anchored at t = 0
        dz0 = pts[0]['dz']
        dl0 = abs(C_LABEL - pts[0]['ell_s'])
        for branch in (pre, post):
            tb = np.array([p['t'] for p in branch])
            els = np.array([p['ell_s'] for p in branch])
            bzs = np.array([p['bz_0'] for p in branch])
            dz_asymp = dz0 + (bzs / KAPPA) * np.log(dl0 / np.abs(C_LABEL - els))
            ax2.plot(tb, dz_asymp, color='black', lw=0.75, ls='--', zorder=5)

        if abs(ep - 0.10) < 1e-6:
            snap_pts = [p for p in pts if round(p['t'], 4) in TIMES]
            ax2.scatter(
                [p['t'] for p in snap_pts], [p['dz'] for p in snap_pts],
                facecolor='white', edgecolor='black', s=26, linewidth=0.9, zorder=7,
            )

    ax2.axvline(tc_ref, color='black', lw=0.75, ls=':', zorder=2)
    ax2.set_ylim(0.0, 1.32)
    ax2.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax2.set_xticks([0.0, 0.018, round(tc_ref, 4), 0.054, 0.072, 0.090])
    ax2.set_xticklabels(['0.000', '0.018', r'$t_c$', '0.054', '0.072', '0.090'])
    ax2.tick_params(direction='in', top=True, right=True, labelsize=8.5)
    ax2.set_xlabel('$t$', fontsize=10)
    ax2.set_ylabel(r'$\Delta z$', fontsize=10)
    ax2.text(0.003, 1.18, '(b)', fontsize=9.8, color='black')

    if is_en:
        leg2 = [
            Line2D([0], [0], color=styles[0.15]['color'], lw=styles[0.15]['lw'], label=r'$\epsilon = 0.15$'),
            Line2D([0], [0], color=styles[0.10]['color'], lw=styles[0.10]['lw'], label=r'$\epsilon = 0.10$'),
            Line2D([0], [0], color=styles[0.05]['color'], lw=styles[0.05]['lw'], label=r'$\epsilon = 0.05$'),
            Line2D([0], [0], color='black', lw=0.75, ls='--', label='Logarithmic estimate'),
        ]
    else:
        leg2 = [
            Line2D([0], [0], color=styles[0.15]['color'], lw=styles[0.15]['lw'], label=r'$\epsilon = 0.15$'),
            Line2D([0], [0], color=styles[0.10]['color'], lw=styles[0.10]['lw'], label=r'$\epsilon = 0.10$'),
            Line2D([0], [0], color=styles[0.05]['color'], lw=styles[0.05]['lw'], label=r'$\epsilon = 0.05$'),
            Line2D([0], [0], color='black', lw=0.75, ls='--', label='对数近似'),
        ]
    ax2.legend(handles=leg2, loc='upper right', frameon=False, fontsize=8.0, handlelength=1.7, labelspacing=0.25)

    suffix = '_en' if is_en else ''
    stem = f'reconnection_scaling{suffix}'
    fig.savefig(OUT / f'{stem}.png', dpi=240, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(OUT / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.04)
    for ext in ('pdf', 'png'):
        shutil.copy2(OUT / f'{stem}.{ext}', FIGDIR / f'{stem}.{ext}')
    plt.close(fig)


def draw(runs, zh=False):
    OUT.mkdir(exist_ok=True)
    FIGDIR.mkdir(exist_ok=True)
    report = {'grid_N': GRID, 'c': C_LABEL, 'runs': runs}
    (OUT / 'scaling_diagnostics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    write_series(runs, OUT / 'diagnostics.csv')
    render_scaling_figure(runs)
    if zh:
        render_scaling_figure(runs, lang='zh')
    print('Saved Figure 2 in', FIGDIR)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--recompute', action='store_true', help='refresh all three ADM trajectories')
    mode.add_argument('--published', action='store_true', help='redraw directly from results/diagnostics.csv')
    parser.add_argument('--zh', action='store_true', help='also draw the Chinese version')
    args = parser.parse_args()
    if args.published:
        results = read_series(HERE / 'results/diagnostics.csv')
    else:
        results = [get_run(Parameters(eps=e), args.recompute) for e in TWISTS]
    draw(results, args.zh)
