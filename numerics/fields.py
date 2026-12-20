"""Cubic interpolation, ideal transport and field lines on a single slice."""
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

C = 1.006
Y = 0.7


class FieldSlice:
    def __init__(self, x, metric_z):
        """metric_z contains the three components gamma_iz."""
        self.x = x
        self.ell = np.sqrt(metric_z[..., 2])
        self.spline = RectBivariateSpline(x, x, self.ell)
        self.ax = RectBivariateSpline(x, x, metric_z[..., 0]/self.ell)
        self.ay = RectBivariateSpline(x, x, metric_z[..., 1]/self.ell)
        self.saddle = float(self.spline.ev(0., 0.))
        self.windows = {}
        for name in 'ABCD':
            y = Y if name in 'AB' else -Y
            interval = (-1.2, -0.008) if name in 'AC' else (0.008, 1.2)
            x0 = brentq(lambda u: float(self.spline.ev(u, y))-C, *interval, xtol=1e-11)
            self.windows[name] = (x0, y)

    def fxy(self, x, y):
        return float(self.ay.ev(x, y, dx=1) - self.ax.ev(x, y, dy=1))

    def transport(self, g, k):
        """Velocity, tangent norm and all four components of i_u F."""
        ell_t = k[..., 2, 2]/self.ell
        fti = (2*k[..., :2, 2]/self.ell[..., None]
               - g[..., :2, 2]*ell_t[..., None]/self.ell[..., None]**2)
        points = np.array(list(self.windows.values())).T
        def sample(values):
            return RectBivariateSpline(self.x, self.x, values).ev(*points)
        gx = self.spline.ev(*points, dx=1)
        et = sample(ell_t)
        vx = -et/gx
        speed2 = sample(g[..., 0, 0])*vx**2
        ftx, fty = sample(fti[..., 0]), sample(fti[..., 1])
        fxy = self.ay.ev(*points, dx=1) - self.ax.ev(*points, dy=1)
        residual = np.array([-vx*ftx, ftx, fty+vx*fxy, et+vx*gx])
        return {
            name: dict(x=x, y=y, v_x=float(vx[i]), speed_squared=float(speed2[i]),
                       u_norm=float(speed2[i]-1), iuF_components=residual[:, i].tolist(),
                       iuF_max_abs=float(np.max(np.abs(residual[:, i]))))
            for i, (name, (x, y)) in enumerate(self.windows.items())
        }

    def line(self, source, max_step=0.008):
        """Integrate Eq. (32) using y before the crossing and x afterwards."""
        before = self.saddle < C
        target = ({'C': 'A', 'B': 'D'} if before else {'C': 'D', 'B': 'A'})[source]
        axis = 1 if before else 0
        start, end = self.windows[source], self.windows[target]
        grid = np.linspace(start[axis], end[axis], 400)

        def rhs(s, p):
            x, y = (p[0], s) if before else (s, p[0])
            gx = float(self.spline.ev(x, y, dx=1))
            gy = float(self.spline.ev(x, y, dy=1))
            if before:
                return -gy/gx, -self.fxy(x, y)/gx
            return -gx/gy, self.fxy(x, y)/gy

        sol = solve_ivp(rhs, (grid[0], grid[-1]), [start[1-axis], 0.],
                        t_eval=grid, rtol=2e-8, atol=1e-10, method='DOP853', max_step=max_step)
        if not sol.success:
            raise RuntimeError(sol.message)
        xy = (sol.y[0], grid) if before else (grid, sol.y[0])
        return source, target, np.column_stack((*xy, sol.y[1]))

    def panel(self, t, max_step=0.01):
        return dict(t=t, ell_s=self.saddle, windows=self.windows, spline=self.spline,
                    curves=[self.line(src, max_step) for src in 'CB'])
