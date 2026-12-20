"""Small-grid checks and regression tests for the paper data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from numerics import adm, runs
from numerics.fields import FieldSlice, C


class EvolutionTests(unittest.TestCase):
    def setUp(self):
        self.solver = adm.Solver(adm.Parameters(n=41))

    def test_twist_and_expansion_at_origin(self):
        s = self.solver
        f = FieldSlice(s.x, s.g0[..., :, 2])
        self.assertAlmostEqual(f.saddle, 1.0)
        self.assertAlmostEqual(f.fxy(0, 0), s.params.eps, places=4)
        self.assertAlmostEqual(s.k0[20, 20, 2, 2], s.params.H)
        no_twist = adm.Solver(adm.Parameters(n=41, eps=0.0))
        self.assertEqual(no_twist.w_max, 0.)
        self.assertFalse(no_twist.g0[..., 1, 2].any())

    def test_flat_ricci(self):
        shape = self.solver.g0.shape
        g = np.broadcast_to(np.eye(3), shape)
        ric, inv = adm.ricci(g, self.solver.dx)
        # Two finite differences amplify boundary roundoff by 1/dx².
        tol = 8*np.finfo(float).eps/self.solver.dx**2
        np.testing.assert_allclose(ric, 0., atol=tol)
        np.testing.assert_array_equal(ric[2:-2, 2:-2], 0.)
        np.testing.assert_array_equal(inv, g)

    def test_refinement_leaves_main_trajectory_unchanged(self):
        fine = list(self.solver.samples())
        main = list(self.solver.samples(refine=False))
        self.assertEqual(len(fine), 43)
        self.assertEqual(len(main), 31)
        self.assertEqual([t for t, *_ in fine], sorted({t for t, *_ in fine}))
        sampled = {t: (g, k, rms) for t, g, k, rms in fine}
        for t, g, k, rms in main:
            for value, reference in zip(sampled[t], (g, k, rms)):
                np.testing.assert_array_equal(value, reference)
        for new, old in ((g, self.solver.g0), (k, self.solver.k0)):
            np.testing.assert_array_equal(new[:adm.LAYER], old[:adm.LAYER])
            np.testing.assert_array_equal(new[:, -adm.LAYER:], old[:, -adm.LAYER:])

    def test_rms_from_constraint(self):
        s = self.solver
        t, g, k, rms = list(s.samples(refine=False))[4]
        ric, inv = adm.ricci(g, s.dx)
        def trace(a):
            return np.trace(a, axis1=-2, axis2=-1)
        residual = trace(inv @ ric) + trace(inv @ k)**2 - trace(inv @ k @ inv @ k)
        expected = np.sqrt(np.mean(residual[s.interior]**2))
        self.assertAlmostEqual(rms, expected, places=13)

    def test_cache_reuse_and_invalidation(self):
        p = self.solver.params
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'N41'
            with patch.object(runs, 'run_dir', return_value=folder):
                run = runs.get_run(p)
                self.assertEqual(len(list(folder.glob('*.npz'))), 4)
                with patch.object(runs, 'compute', side_effect=AssertionError('cache miss')):
                    self.assertEqual(runs.get_run(p), run)
                    self.assertEqual(len(runs.load_panel(run, 0)['curves']), 2)
                    with self.assertRaisesRegex(AssertionError, 'cache miss'):
                        runs.get_run(adm.Parameters(n=41, H=0.17))
                    with self.assertRaisesRegex(AssertionError, 'cache miss'):
                        runs.get_run(p, recompute=True)
                    (folder / runs.slice_name(0)).unlink()
                    with self.assertRaisesRegex(AssertionError, 'cache miss'):
                        runs.get_run(p)

    def test_movie_times(self):
        with self.assertRaises(ValueError):
            list(self.solver.evolve_steps([0.003, 0.002]))
        with self.assertRaises(ValueError):
            list(self.solver.evolve_steps([0.004]))


class PaperTests(unittest.TestCase):
    def test_published_bounds(self):
        path = Path(__file__).resolve().parents[1] / 'results/diagnostics.csv'
        for run in runs.read_series(path):
            rows = run['records']
            self.assertEqual(len(rows), 43)
            self.assertLess(max(r['ham_rms'] for r in rows), 8e-3)
            self.assertLess(max(r['max_iuF_abs'] for r in rows), 1e-10)
            self.assertLess(max(r['max_speed_squared'] for r in rows), 1)
            saddle = {r['t']: r['ell_s'] for r in rows}
            self.assertLess(saddle[0.036], C)
            self.assertGreater(saddle[0.039], C)
            self.assertLess(0.036, run['t_c'])
            self.assertLess(run['t_c'], 0.039)


if __name__ == '__main__':
    unittest.main()
