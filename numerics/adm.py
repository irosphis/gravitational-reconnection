"""Vacuum ADM equations in geodesic slicing, with k = + (d gamma/dt) / 2."""
from dataclasses import dataclass
import numpy as np
from scipy.fft import dstn, idstn
from scipy.special import expit

GRID = 241
EPS = 0.10
TWISTS = (0.05, EPS, 0.15)
DT = 0.003
STEPS = 30
TIMES = (0.0, 0.036, 0.039, 0.09)
LAYER = 4


@dataclass(frozen=True)
class Parameters:
    n: int = GRID
    eps: float = EPS
    radius: float = 1.5
    kappa: float = 1.0
    a0: float = 0.8
    H: float = 0.16


def solve_constraint(source, dx):
    """Dirichlet solve of Δw = -source exp(-2w) by sine transforms."""
    n = len(source) - 2
    eigen = (-4 / dx**2) * np.sin(np.pi * np.arange(1, n+1) / (2*(n+1)))**2
    eigen = eigen[:, None] + eigen[None, :]
    w = np.zeros_like(source)
    inner = w[1:-1, 1:-1]
    for _ in range(500):
        rhs = -source[1:-1, 1:-1] * np.exp(-2*inner)
        updated = idstn(dstn(rhs, type=1, norm='ortho') / eigen, type=1, norm='ortho')
        error = np.max(np.abs(updated - inner))
        inner[:] = updated
        if error < 1e-12:
            return w
    raise RuntimeError(f'Hamiltonian constraint solve failed, last update {error:g}')


def initial_data(p, x, y, dx):
    phi = 0.5 * p.kappa * (x**2 - y**2)
    ell = np.exp(phi)
    s = (x**2 + y**2) / p.a0**2
    chi = np.zeros_like(s)
    chi[s <= 0.25] = 1
    mid = (0.25 < s) & (s < 1)
    u = (s[mid] - 0.25) / 0.75
    chi[mid] = expit(1/u - 1/(1-u))
    derivative = np.zeros_like(s)
    derivative[mid] = chi[mid]*(1-chi[mid])*(-1/u**2 - 1/(1-u)**2)/0.75
    ax = chi + x*derivative*2*x/p.a0**2
    source = (p.eps**2/4) * np.exp(2*phi + phi**2) * ax**2
    w = solve_constraint(source, dx)
    q = np.exp(2 * (-0.5*phi**2 + w))
    beta = p.eps * (x*chi)
    g = np.zeros(x.shape + (3, 3))
    k = np.zeros_like(g)
    g[..., 0, 0] = q
    g[..., 1, 1] = q + ell**2 * beta**2
    g[..., 2, 2] = ell**2
    g[..., 1, 2] = g[..., 2, 1] = ell**2 * beta
    k[..., 2, 2] = p.H*ell
    k[..., 1, 2] = k[..., 2, 1] = p.H*ell*beta
    k[..., 1, 1] = p.H*ell*beta**2
    return g, k, float(w.max())


def ricci(g, dx):
    """Spatial Ricci tensor. Only x and y derivatives contribute.

    Keep grid axes last for contiguous component operations. Differentiate
    just the Christoffel components present in the two contractions.
    """
    inv = np.linalg.inv(g)
    metric = np.ascontiguousarray(g.transpose(2, 3, 0, 1))
    dg = np.zeros((3,) + metric.shape)
    for a in (0, 1):
        dg[a] = np.gradient(metric, dx, axis=2+a, edge_order=2)
    lower = dg.swapaxes(0, 1) + dg.transpose(1, 2, 0, 3, 4) - dg
    raised = np.einsum('...kl,...lij->...kij', inv,
                       np.ascontiguousarray(lower.transpose(3, 4, 0, 1, 2)), optimize=True)
    gamma = 0.5 * np.ascontiguousarray(raised.transpose(2, 3, 4, 0, 1))
    del raised, dg, lower, metric
    # d_k Gamma^k_ij and d_j Gamma^k_ik (no sum over k yet).
    div = [np.gradient(gamma[a], dx, axis=2+a, edge_order=2) for a in (0, 1)]
    diag = np.stack([gamma[a, :, a] for a in range(3)])
    dtrace = [np.gradient(diag, dx, axis=2+a, edge_order=2) for a in (0, 1)]
    trace = np.trace(gamma, axis1=0, axis2=2)
    result = np.zeros((3, 3) + g.shape[:2], dtype=g.dtype)
    for i in range(3):
        for j in range(3):
            for a in range(3):
                result[i, j] += ((div[a][i, j] if a < 2 else 0)
                                 - (dtrace[j][a, i] if j < 2 else 0))
                result[i, j] += gamma[a, i, j] * trace[a]
                for b in range(3):
                    result[i, j] -= gamma[a, i, b] * gamma[b, j, a]
    ric = 0.5 * (result + result.swapaxes(0, 1))
    return np.ascontiguousarray(ric.transpose(2, 3, 0, 1)), inv


class Solver:
    def __init__(self, params=Parameters()):
        self.params = params
        if params.n < 2*LAYER+3 or params.n % 2 == 0:
            raise ValueError('Use an odd grid with the origin at a grid point and an interior.')
        self.x = np.linspace(-params.radius, params.radius, params.n)
        self.dx = self.x[1] - self.x[0]
        x, y = np.meshgrid(self.x, self.x, indexing='ij')
        self.interior = x**2 + y**2 < 0.9**2
        self.g0, self.k0, self.w_max = initial_data(params, x, y, self.dx)

    def _boundary(self, g, k):
        for val, initial in ((g, self.g0), (k, self.k0)):
            val[:LAYER] = initial[:LAYER]
            val[-LAYER:] = initial[-LAYER:]
            val[:, :LAYER] = initial[:, :LAYER]
            val[:, -LAYER:] = initial[:, -LAYER:]
        return g, k

    def rhs(self, g, k, *, measure=False):
        """Reuse curvature and k_ia k^a_j for the Hamiltonian diagnostic."""
        ric, inv = ricci(g, self.dx)
        tr = np.einsum('...ij,...ij->...', inv, k)
        kk = np.einsum('...ik,...kl,...lj->...ij', k, inv, k)
        rms = None
        if measure:
            scalar = np.einsum('...ij,...ij->...', inv, ric)
            ham = scalar + tr**2 - np.einsum('...ij,...ij->...', inv, kk)
            rms = float(np.sqrt(np.mean(ham[self.interior]**2)))
            if not np.isfinite(rms):
                raise FloatingPointError('Nonfinite Hamiltonian constraint residual')
        return 2*k, -ric + 2*kk - tr[..., None, None]*k, rms

    def step(self, g, k, dt, first=None):
        """Midpoint RK2 with the same boundary data at both stages."""
        dg, dk, _ = self.rhs(g, k) if first is None else first
        mid = self._boundary(g + dt/2*dg, k + dt/2*dk)
        dg, dk, _ = self.rhs(*mid)
        return self._boundary(g + dt*dg, k + dt*dk)

    def samples(self, *, refine=True):
        """Yield (time, metric, curvature, residual) without retaining a history.

        Fine samples branch from the regular trajectory. The next regular
        point always takes a full step from its original starting state.
        """
        g, k = self.g0, self.k0
        for i in range(STEPS+1):
            first = self.rhs(g, k, measure=True)
            yield round(i*DT, 6), g, k, first[2]
            if i == STEPS:
                break
            if refine and 11 <= i <= 13:
                gf, kf, fine = g, k, first
                for j in range(1, 5):
                    gf, kf = self.step(gf, kf, DT/5, fine)
                    fine = self.rhs(gf, kf, measure=True)
                    yield round((i+j/5)*DT, 6), gf, kf, fine[2]
            g, k = self.step(g, k, DT, first)

    def evolve_steps(self, times):
        """Continuous RK2 trajectory for the animation time grid."""
        g, k = self.g0, self.k0
        prev = 0.0
        yield prev, g, k
        for t in times:
            if not prev < t <= prev + DT + 1e-12:
                raise ValueError(f'Expected increasing times with step at most {DT}')
            g, k = self.step(g, k, t-prev)
            yield t, g, k
            prev = t
