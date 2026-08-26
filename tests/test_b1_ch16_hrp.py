"""
Unit and Property Tests for Book 1 Chapter 16 (Hierarchical Risk Parity)
"""

import unittest
import pandas as pd
import numpy as np
from src.risk.hrp import hrp_portfolio


class TestB1CH16HRP(unittest.TestCase):

    def test_hrp_weights_properties(self):
        np.random.seed(42)
        # 4 assets with different volatilities
        returns = pd.DataFrame({
            "BTC": np.random.normal(0, 0.04, 300),
            "ETH": np.random.normal(0, 0.04, 300),
            "SOL": np.random.normal(0, 0.08, 300),  # High vol
            "USDC": np.random.normal(0, 0.001, 300) # Low vol
        })
        
        weights = hrp_portfolio(returns)
        # Weights must sum to 1.0
        self.assertAlmostEqual(weights.sum(), 1.0, places=4)
        # All weights non-negative (long-only)
        self.assertTrue((weights >= 0).all())
        # Low volatility asset (USDC) should get higher weight than high volatility asset (SOL)
        self.assertGreater(weights["USDC"], weights["SOL"])


if __name__ == '__main__':
    unittest.main()