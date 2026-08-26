"""
Unit and Property Tests for Book 1 Chapter 14 (Backtest Statistics & DSR)
"""

import unittest
import pandas as pd
import numpy as np
from src.validation.backtest_stats import get_psr, get_dsr, get_hhi, get_drawdown_series


class TestB1CH14Stats(unittest.TestCase):

    def test_psr_and_dsr(self):
        np.random.seed(42)
        # Consistent positive return series (Sharpe ~ 2.0)
        returns = pd.Series(np.random.normal(0.01, 0.02, size=500))
        
        psr = get_psr(returns, benchmark_sr=0.0)
        self.assertGreater(psr, 0.95)
        
        # When penalizing for 1,000 multiple testing trials, DSR should be strictly lower than PSR
        dsr = get_dsr(returns, num_trials=1000, var_sr_trials=1.0)
        self.assertLess(dsr, psr)

    def test_hhi_concentration(self):
        # Evenly distributed returns: low HHI
        even_returns = pd.Series([1.0] * 100)
        self.assertAlmostEqual(get_hhi(even_returns), 0.01, places=4)
        
        # Single outlier trade making all profit: HHI = 1.0
        concentrated = pd.Series([100.0] + [0.0] * 99)
        self.assertAlmostEqual(get_hhi(concentrated), 1.0, places=4)

    def test_drawdown_series(self):
        equity = pd.Series([100, 110, 120, 90, 100, 130])
        dd, max_dd, max_tuw = get_drawdown_series(equity)
        
        # Max drawdown from 120 to 90 is -25%
        self.assertAlmostEqual(max_dd, -0.25, places=4)
        self.assertEqual(max_tuw, 2)


if __name__ == '__main__':
    unittest.main()