"""
Unit and Property Tests for Book 3 Chapter 11 (Pairs Trading OU Calibration)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.ou_process import fit_ou_process


class TestB3CH11OU(unittest.TestCase):

    def test_ou_fit_synthetic_mean_reversion(self):
        np.random.seed(42)
        # Synthetic OU path with mean 0.0, mean reversion speed theta = 0.1
        n = 500
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = x[i - 1] + 0.1 * (0.0 - x[i - 1]) + np.random.normal(0, 0.05)
            
        spread = pd.Series(x)
        res = fit_ou_process(spread, dt=1.0)
        
        self.assertIn("theta", res)
        self.assertIn("half_life", res)
        self.assertAlmostEqual(res["mu"], 0.0, places=1)
        self.assertGreater(res["theta"], 0.0)
        self.assertGreater(res["half_life"], 0.0)


if __name__ == '__main__':
    unittest.main()