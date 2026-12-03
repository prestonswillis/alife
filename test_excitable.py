"""Regression tests for the fixed FitzHugh-Nagumo medium (excitable.py)."""

import unittest

import torch

import excitable as ex
import impulse_test as it


class RestStateTests(unittest.TestCase):
    def test_rest_state_is_fixed_point(self):
        u, v = ex.rest_state()
        du = u - u ** 3 / 3.0 - v
        dv = ex.FHN_EPS * (u + ex.FHN_A - ex.FHN_B * v)
        self.assertAlmostEqual(du, 0.0, places=6)
        self.assertAlmostEqual(dv, 0.0, places=6)

    def test_uniform_rest_field_does_not_move(self):
        self.assertLess(it.rest_stability(ticks=200), 1e-6)


class LaplacianTests(unittest.TestCase):
    def test_no_flux_boundary_conserves_total(self):
        torch.manual_seed(0)
        u = torch.randn(16, 16)
        self.assertAlmostEqual(float(ex.laplacian(u).sum()), 0.0, places=4)

    def test_constant_field_has_zero_laplacian(self):
        u = torch.full((8, 8), 0.7)
        self.assertLess(float(ex.laplacian(u).abs().max()), 1e-6)


class ExcitabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sweep = {amp: (fired, peak) for amp, fired, peak, _ in it.threshold_sweep()}

    def test_subthreshold_impulse_does_not_fire(self):
        fired, _ = self.sweep[1.0]
        self.assertFalse(fired)

    def test_suprathreshold_impulse_fires(self):
        fired, _ = self.sweep[2.0]
        self.assertTrue(fired)

    def test_peak_is_stereotyped_above_threshold(self):
        # Above threshold, a larger impulse should not produce a larger pulse.
        _, peak_2 = self.sweep[2.0]
        _, peak_4 = self.sweep[4.0]
        self.assertLess(abs(peak_2 - peak_4), 0.15)

    def test_refractory_suppresses_early_second_pulse(self):
        counts = dict(it.refractory_check())
        self.assertEqual(counts[150], 1)
        self.assertEqual(counts[350], 1)

    def test_second_pulse_returns_after_recovery(self):
        counts = dict(it.refractory_check())
        self.assertEqual(counts[550], 2)


if __name__ == "__main__":
    unittest.main()
