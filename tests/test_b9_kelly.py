"""
Unit and Property Tests for Book 9 (Kelly Criterion Multi-Asset)
"""

import unittest
import pandas as pd
import numpy as np
from src.risk.multi_asset_kelly import multi_asset_kelly_weights


class TestB9Kelly(unittest.TestCase):

    def test_multi_asset_kelly_allocation(self):
        # 3 assets: BTC (high return, high vol), ETH (medium return, high vol), SOL (low return, high vol)
        mu = pd.Series([0.15, 0.10, 0.02], index=["BTC", "ETH", "SOL"])
        cov = pd.DataFrame([
            [0.09, 0.05, 0.03],
            [0.05, 0.08, 0.03],
            [0.03, 0.03, 0.10]
        ], index=["BTC", "ETH", "SOL"], columns=["BTC", "ETH", "SOL"])
        
        weights = multi_asset_kelly_weights(
            expected_excess_returns=mu,
            cov_matrix=cov,
            fractional_multiplier=0.5,
            max_total_leverage=1.5
        )
        
        self.assertEqual(len(weights), 3)
        # Highest Sharpe asset (BTC) must get highest allocation
        self.assertGreater(weights["BTC"], weights["SOL"])
        # Gross leverage bounded by max_total_leverage
        self.assertLessEqual(np.sum(np.abs(weights)), 1.5001)


if __name__ == '__main__':
    unittest.main()