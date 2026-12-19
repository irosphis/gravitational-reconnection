#!/usr/bin/env python3
"""Compute and plot the minimum distance and axial displacement in Figure 2."""
from pathlib import Path
import json
import shutil
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.fft import dstn, idstn
from scipy.special import expit
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
FIGDIR = HERE / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIGDIR.mkdir(parents=True, exist_ok=True)

N = 241
R = 1.5
KAPPA = 1.0
A0 = 0.8
H = 0.16
C_LABEL = 1.006
Y_WIN = 0.7
T_END = 0.09
DT = 0.003
EPS_LIST = [0.05, 0.10, 0.15]

STATIC_FONT_CANDIDATES = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf',
    str(Path.home() / '.nix-profile/share/texmf/fonts/opentype/public/fandol/FandolSong-Regular.otf'),
    str(Path.home() / '.nix-profile/share/texmf/fonts/opentype/public/fandol/FandolHei-Regular.otf'),
]
for fp in STATIC_FONT_CANDIDATES:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)

static_families = {
    f.name for f in font_manager.fontManager.ttflist
    if not f.fname.endswith('-VF.otf.ttc')
}
preferred_zh_font = 'DejaVu Serif'
for cand in ['FandolSong', 'Noto Serif CJK SC', 'Noto Sans CJK SC', 'Noto Sans CJK JP', 'FandolHei']:
    if cand in static_families:
        preferred_zh_font = cand
        break

preferred_en_font = 'DejaVu Serif'
for cand in ['Liberation Serif', 'Times New Roman', 'STIXGeneral', 'DejaVu Serif']:
    if cand in static_families:
        preferred_en_font = cand
        break

x = np.linspace(-R, R, N)
y = x.copy()
dx = x[1] - x[0]
xx, yy = np.meshgrid(x, y, indexing='ij')
phi = 0.5 * KAPPA * (xx ** 2 - yy ** 2)
ell0 = np.exp(phi)
sigma0 = -0.5 * phi ** 2

s_rad = (xx ** 2 + yy ** 2) / A0 ** 2
chi = np.zeros_like(s_rad)
chi_prime = np.zeros_like(s_rad)
chi[s_rad <= 0.25] = 1.0
mid_mask = (s_rad > 0.25) & (s_rad < 1.0)
u_val = (s_rad[mid_mask] - 0.25) / 0.75
v_val = 1.0 / u_val - 1.0 / (1.0 - u_val)
cm = expit(v_val)
chi[mid_mask] = cm
chi_prime[mid_mask] = cm * (1.0 - cm) * (-1.0 / u_val ** 2 - 1.0 / (1.0 - u_val) ** 2) / 0.75
a_prof = xx * chi
ax_prof = chi + xx * chi_prime * 2.0 * xx / A0 ** 2

n_in = N - 2
freq = np.arange(1, n_in + 1)
lambda1 = (-4.0 / dx ** 2) * np.sin(np.pi * freq / (2.0 * (n_in + 1))) ** 2
LAP_EIG = lambda1[:, None] + lambda1[None, :]


def poisson(F):
    Fhat = dstn(F[1:-1, 1:-1], type=1, norm='ortho')
    ans = idstn(Fhat / LAP_EIG, type=1, norm='ortho')
    out = np.zeros_like(F)
    out[1:-1, 1:-1] = ans
    return out


def derivatives(arr):
    d1 = np.gradient(arr, dx, axis=0, edge_order=2)
    d2 = np.gradient(arr, dx, axis=1, edge_order=2)
    return np.stack([d1, d2, np.zeros_like(arr)], axis=2)


def ricci(g):
    gi = np.linalg.inv(g)
    dg = derivatives(g)
    S = np.empty_like(dg)
    for ll in range(3):
        for i in range(3):
            for j in range(3):
                S[..., ll, i, j] = dg[..., i, ll, j] + dg[..., j, ll, i] - dg[..., ll, i, j]
    G = 0.5 * np.einsum('...kl,...lij->...kij', gi, S, optimize=True)
    dG = derivatives(G)
    Ric = np.zeros_like(g)
    for i in range(3):
        for j in range(3):
            for k_idx in range(3):
                Ric[..., i, j] += dG[..., k_idx, k_idx, i, j] - dG[..., j, k_idx, i, k_idx]
                Ric[..., i, j] += G[..., k_idx, i, j] * np.trace(G[..., :, k_idx, :], axis1=-2, axis2=-1)
                for ll in range(3):
                    Ric[..., i, j] -= G[..., k_idx, i, ll] * G[..., ll, j, k_idx]
    return 0.5 * (Ric + Ric.swapaxes(-1, -2)), gi


def rhs_adm(g, k):
    R_ij, gi = ricci(g)
    tr = np.einsum('...ij,...ij->...', gi, k)
    kig = np.einsum('...ik,...kl,...lj->...ij', k, gi, k)
    return 2.0 * k, -R_ij + 2.0 * kig - tr[..., None, None] * k


LAYER = 4


def set_boundary(g, k, g0, k0):
    for obj, ref in [(g, g0), (k, k0)]:
        obj[:LAYER] = ref[:LAYER]
        obj[-LAYER:] = ref[-LAYER:]
        obj[:, :LAYER] = ref[:, :LAYER]
        obj[:, -LAYER:] = ref[:, -LAYER:]
    return g, k


def step_rk2(g, k, dt, g0, k0):
    f1, g1 = rhs_adm(g, k)
    gm, km = set_boundary(g + 0.5 * dt * f1, k + 0.5 * dt * g1, g0, k0)
    f2, g2 = rhs_adm(gm, km)
    return set_boundary(g + dt * f2, k + dt * g2, g0, k0)


def measure_slice(t_val, g):
    ell = np.sqrt(g[..., 2, 2])
    s_ell = RectBivariateSpline(x, y, ell)
    a_x = RectBivariateSpline(x, y, g[..., 0, 2] / ell)
    a_y = RectBivariateSpline(x, y, g[..., 1, 2] / ell)
    ell_s = float(s_ell.ev(0.0, 0.0))
    bz_0 = float(a_y.ev(0.0, 0.0, dx=1) - a_x.ev(0.0, 0.0, dy=1))

    if abs(ell_s - C_LABEL) < 1.5e-5:
        return {'t': round(t_val, 6), 'ell_s': ell_s, 'bz_0': bz_0, 'r_min': None, 'dz': None}

    def val(xv, yv):
        return float(s_ell.ev(xv, yv))

    def grad(xv, yv):
        return float(s_ell.ev(xv, yv, dx=1)), float(s_ell.ev(xv, yv, dy=1))

    def bz(xv, yv):
        return float(a_y.ev(xv, yv, dx=1) - a_x.ev(xv, yv, dy=1))

    x_left_bot = brentq(lambda xv: val(xv, -Y_WIN) - C_LABEL, -1.2, -0.008, xtol=1e-11)
    x_left_top = brentq(lambda xv: val(xv,  Y_WIN) - C_LABEL, -1.2, -0.008, xtol=1e-11)
    x_right_bot = brentq(lambda xv: val(xv, -Y_WIN) - C_LABEL, 0.008, 1.2, xtol=1e-11)

    if ell_s < C_LABEL:
        # C -> A
        ys = np.linspace(-Y_WIN, Y_WIN, 400)
        sol = solve_ivp(
            lambda yv, p: [-grad(p[0], yv)[1] / grad(p[0], yv)[0], -bz(p[0], yv) / grad(p[0], yv)[0]],
            (ys[0], ys[-1]), [x_left_bot, 0.0],
            t_eval=ys, rtol=2e-8, atol=1e-10, method='DOP853', max_step=0.008,
        )
        r_min = float(np.hypot(sol.y[0], ys).min())
        dz = float(sol.y[1, -1])
    else:
        # C -> D
        xs = np.linspace(x_left_bot, x_right_bot, 400)
        sol = solve_ivp(
            lambda xv, p: [-grad(xv, p[0])[0] / grad(xv, p[0])[1], bz(xv, p[0]) / grad(xv, p[0])[1]],
            (xs[0], xs[-1]), [-Y_WIN, 0.0],
            t_eval=xs, rtol=2e-8, atol=1e-10, method='DOP853', max_step=0.008,
        )
        r_min = float(np.hypot(xs, sol.y[0]).min())
        dz = float(sol.y[1, -1])

    return {'t': round(t_val, 6), 'ell_s': ell_s, 'bz_0': bz_0, 'r_min': r_min, 'dz': dz}


def run_eps(eps):
    t0 = time.time()
    C_src = (eps ** 2 / 4.0) * np.exp(2.0 * phi + phi ** 2) * ax_prof ** 2
    w = np.zeros_like(xx)
    for _ in range(500):
        nw = poisson(-C_src * np.exp(-2.0 * w))
        if np.max(np.abs(nw - w)) < 1e-12:
            w = nw
            break
        w = nw
    sigma = sigma0 + w
    qxy = np.exp(2.0 * sigma)
    Ay = eps * a_prof

    g0 = np.zeros((N, N, 3, 3))
    k0 = np.zeros_like(g0)
    g0[..., 0, 0] = qxy
    g0[..., 1, 1] = qxy + ell0 ** 2 * Ay ** 2
    g0[..., 2, 2] = ell0 ** 2
    g0[..., 1, 2] = g0[..., 2, 1] = ell0 ** 2 * Ay

    k0[..., 2, 2] = H * ell0
    k0[..., 1, 2] = k0[..., 2, 1] = H * ell0 * Ay
    k0[..., 1, 1] = H * ell0 * Ay ** 2

    g, k = g0.copy(), k0.copy()
    records = [measure_slice(0.0, g)]
    num_steps = int(round(T_END / DT))

    for step_idx in range(num_steps):
        t_curr = step_idx * DT
        # Add fine sub-samples around t_c ~ 0.03752 (between 0.033 and 0.042)
        if 0.0329 < t_curr < 0.0419:
            sub_n = 5
            dt_sub = DT / sub_n
            gs, ks = g.copy(), k.copy()
            for s_i in range(1, sub_n):
                gs, ks = step_rk2(gs, ks, dt_sub, g0, k0)
                records.append(measure_slice(t_curr + s_i * dt_sub, gs))
        g, k = step_rk2(g, k, DT, g0, k0)
        records.append(measure_slice((step_idx + 1) * DT, g))

    # Compute crossing time t_c by linear interpolation across C_LABEL
    tc = None
    for a_rec, b_rec in zip(records[:-1], records[1:]):
        if (a_rec['ell_s'] - C_LABEL) * (b_rec['ell_s'] - C_LABEL) <= 0:
            tc = a_rec['t'] + (C_LABEL - a_rec['ell_s']) / (b_rec['ell_s'] - a_rec['ell_s']) * (b_rec['t'] - a_rec['t'])
            break

    print(f'eps={eps:.2f} done in {time.time() - t0:.1f}s: w_max={w.max():.6f}, t_c={tc:.6f}, ell_s(0.09)={records[-1]["ell_s"]:.6f}')
    return {'eps': eps, 'w_max': float(w.max()), 't_c': float(tc), 'records': records}


cache_path = OUT / 'scaling_diagnostics.json'
if cache_path.exists() and '--recompute' not in sys.argv:
    results = json.loads(cache_path.read_text())['runs']
    print('Loaded cached scaling_diagnostics.json')
else:
    results = [run_eps(ep) for ep in EPS_LIST]
    cache_path.write_text(json.dumps({'grid_N': N, 'c': C_LABEL, 'runs': results}, indent=2))
    print('Saved', cache_path)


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
    for r in runs:
        ep = r['eps']
        st = styles[ep]
        pts = [p for p in r['records'] if p['r_min'] is not None]
        pre = [p for p in pts if p['t'] < r['t_c']]
        post = [p for p in pts if p['t'] > r['t_c']]
        # Infer r_min = 0 at the interpolated crossing. This point is not sampled.
        t_pre = [p['t'] for p in pre] + [r['t_c']]
        r_pre = [p['r_min'] for p in pre] + [0.0]
        t_post = [r['t_c']] + [p['t'] for p in post]
        r_post = [0.0] + [p['r_min'] for p in post]
        if abs(ep - 0.10) < 1e-6:
            ax1.plot(t_pre, r_pre, color=st['color'], lw=1.7, zorder=4)
            ax1.plot(t_post, r_post, color=st['color'], lw=1.7, zorder=4)
            # Highlight the four snapshot times from Figure 1
            snap_times = {0.0, 0.036, 0.039, 0.090}
            snap_pts = [p for p in pts if round(p['t'], 4) in snap_times]
            ax1.scatter(
                [p['t'] for p in snap_pts], [p['r_min'] for p in snap_pts],
                facecolor='white', edgecolor='black', s=26, linewidth=0.9, zorder=6,
            )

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
            snap_pts = [p for p in pts if round(p['t'], 4) in {0.0, 0.036, 0.039, 0.090}]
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


render_scaling_figure(results, lang='en')
if '--zh' in sys.argv:
    render_scaling_figure(results, lang='zh')
print('Saved reconnection_scaling figures in', FIGDIR)
