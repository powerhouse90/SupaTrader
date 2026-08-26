"""
Unit and Property Tests for Book 1 Chapter 5 (Fractionally Differentiated Features)
"""

import unittest
import pandas as pd
import numpy as np
from src.features.stationarity import get_fractional_weights, frac_diff_ffd, find_min_d


class TestB1CH5FracDiff(unittest.TestCase):

    def test_fractional_weights_binomial_recursion(self):
        w_d1 = get_fractional_weights(d=1.0, size=5)
        np.testing.assert_array_almost_equal(w_d1[:2], [1.0, -1.0])
        self.assertEqual(len(w_d1), 2)
        
        w_d05 = get_fractional_weights(d=0.5, size=3)
        np.testing.assert_array_almost_equal(w_d05, [1.0, -0.5, -0.125])

    def test_frac_diff_ffd_properties(self):
        dates = pd.date_range("2026-01-01", periods=200, freq="1D")
        np.random.seed(42)
        random_walk = 100.0 + np.cumsum(np.random.normal(0, 1, size=200))
        prices = pd.Series(random_walk, index=dates, name="BTC")
        
        # Fractional differencing with d = 0.4
        fd = frac_diff_ffd(prices, d=0.4, threshold=1e-3)
        self.assertEqual(len(fd), 200)
        valid_vals = fd.dropna()
        self.assertGreater(len(valid_vals), 100)
        
        # Memory preservation: correlation with original price should be strong (> 0.5)
        aligned_orig = prices.loc[valid_vals.index]
        corr = np.corrcoef(aligned_orig, valid_vals)[0, 1]
        self.assertGreater(corr, 0.5)

    def test_find_min_d_optimization(self):
        dates = pd.date_range("2026-01-01", periods=200, freq="1D")
        np.random.seed(42)
        random_walk = 100.0 + np.cumsum(np.random.normal(0, 1, size=200))
        prices = pd.Series(random_walk, index=dates, name="ETH")
        
        min_d, df_res = find_min_d(prices, d_range=np.linspace(0.1, 1.0, 10), threshold=1e-3)
        self.assertGreaterEqual(min_d, 0.1)
        self.assertLessEqual(min_d, 1.0)
        self.assertIn("p_value", df_res.columns)
        self.assertIn("correlation", df_res.columns)


if __name__ == '__main__':
    unittest.main()