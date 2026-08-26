"""
Unit and Property Tests for Books 5 & 7 (Chan: Kalman Filter & Cointegration)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.kalman_filter import KalmanHedgeRatio
from src.features.cointegration import calculate_half_life, engle_granger_cointegration


class TestB7Chan(unittest.TestCase):

    def test_kalman_dynamic_hedge_ratio(self):
        np.random.seed(42)
        n = 300
        px = pd.Series(100.0 + np.cumsum(np.random.normal(0, 1, n)))
        true_beta = np.linspace(2.0, 3.0, n)
        py = pd.Series(true_beta * px.values + 10.0 + np.random.normal(0, 0.5, n))
        
        kf = KalmanHedgeRatio(delta=1e-4, ve=1e-3)
        res_df = kf.batch_process(py, px)
        
        self.assertEqual(len(res_df), n)
        self.assertIn("beta", res_df.columns)
        self.assertIn("z_score", res_df.columns)
        self.assertAlmostEqual(res_df["beta"].iloc[-1], 3.0, delta=0.25)

    def test_half_life_and_cointegration(self):
        np.random.seed(42)
        n = 500
        spread = np.zeros(n)
        for i in range(1, n):
            spread[i] = spread[i - 1] - 0.1 * spread[i - 1] + np.random.normal(0, 1)
            
        hl = calculate_half_life(pd.Series(spread))
        self.assertAlmostEqual(hl, 6.93, delta=2.0)
        
        px = pd.Series(100.0 + np.cumsum(np.random.normal(0, 1, n)))
        py = pd.Series(2.0 * px.values + spread)
        coint_res = engle_granger_cointegration(py, px)
        self.assertTrue(coint_res["is_cointegrated"])
        self.assertAlmostEqual(coint_res["static_beta"], 2.0, delta=0.1)


if __name__ == '__main__':
    unittest.main()