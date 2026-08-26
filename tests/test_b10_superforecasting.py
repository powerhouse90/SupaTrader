"""
Unit and Property Tests for Book 10 (Superforecasting & Brier Calibration)
"""

import unittest
import numpy as np
from src.models.calibration import brier_score_decomposition, platt_scale_probabilities


class TestB10Superforecasting(unittest.TestCase):

    def test_brier_score_decomposition(self):
        # Perfect forecasts: BS = 0
        p_perf = np.array([1.0, 0.0, 1.0, 0.0])
        y_perf = np.array([1.0, 0.0, 1.0, 0.0])
        decomp_perf = brier_score_decomposition(p_perf, y_perf)
        self.assertAlmostEqual(decomp_perf["brier_score"], 0.0, places=4)
        
        # 50/50 guessing on random outcomes: BS = 0.25
        p_guess = np.array([0.5] * 100)
        y_rand = np.random.choice([0.0, 1.0], size=100)
        decomp_guess = brier_score_decomposition(p_guess, y_rand)
        self.assertAlmostEqual(decomp_guess["brier_score"], 0.25, places=2)

    def test_platt_scaling(self):
        # Raw model scores z
        np.random.seed(42)
        z = np.random.normal(0, 1, 200)
        # True probability p = 1 / (1 + exp(-2*z))
        true_prob = 1.0 / (1.0 + np.exp(-2.0 * z))
        y = (np.random.rand(200) < true_prob).astype(float)
        
        A, B = platt_scale_probabilities(z, y)
        # A should be negative because sigmoid is 1/(1+exp(A*z)) matching true -2*z
        self.assertLess(A, 0.0)


if __name__ == '__main__':
    unittest.main()