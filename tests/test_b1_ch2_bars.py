"""
Unit and Property Tests for Book 1 Chapter 2 (Financial Data Structures)
"""

import unittest
import numpy as np
import pandas as pd
from src.features.bars import apply_tick_rule, StandardBarBuilder, ImbalanceBarBuilder
from src.features.cusum import get_cusum_events
from src.features.etf_trick import pca_weights, etf_trick


class TestB1CH2Bars(unittest.TestCase):

    def test_tick_rule(self):
        prices = np.array([100.0, 101.0, 101.0, 100.5, 100.5, 102.0])
        # Expected signs:
        # idx 0: 1 (default)
        # idx 1: 1 (101 > 100)
        # idx 2: 1 (101 == 101 -> inherits prev sign 1)
        # idx 3: -1 (100.5 < 101)
        # idx 4: -1 (100.5 == 100.5 -> inherits prev sign -1)
        # idx 5: 1 (102.0 > 100.5)
        expected = np.array([1, 1, 1, -1, -1, 1], dtype=np.int8)
        signs = apply_tick_rule(prices)
        np.testing.assert_array_equal(signs, expected)

    def test_dollar_bar_builder(self):
        builder = StandardBarBuilder(symbol="BTC-PERP", threshold=10000.0, metric="dollar")
        
        # 3 ticks of $5,000 each -> should produce 1 bar at tick 2, and start accumulating next bar at tick 3
        t1 = builder.process_tick(timestamp=1000, price=100.0, volume=50.0)  # $5,000
        self.assertIsNone(t1)
        
        t2 = builder.process_tick(timestamp=2000, price=105.0, volume=50.0)  # $5,250 -> Total $10,250 >= $10,000
        self.assertIsNotNone(t2)
        self.assertEqual(t2.open, 100.0)
        self.assertEqual(t2.high, 105.0)
        self.assertEqual(t2.low, 100.0)
        self.assertEqual(t2.close, 105.0)
        self.assertEqual(t2.volume, 100.0)
        self.assertEqual(t2.dollar_volume, 10250.0)
        self.assertAlmostEqual(t2.vwap, 102.5, places=4)
        self.assertEqual(t2.tick_count, 2)
        
        t3 = builder.process_tick(timestamp=3000, price=104.0, volume=40.0)  # $4,160
        self.assertIsNone(t3)

    def test_cusum_filter_events(self):
        dates = pd.date_range("2026-01-01", periods=100, freq="1min")
        np.random.seed(42)
        returns = np.random.normal(0, 1, size=100)
        prices = pd.Series(100.0 + np.cumsum(returns), index=dates)
        
        events = get_cusum_events(prices, h=2.0)
        self.assertIsInstance(events, pd.DatetimeIndex)
        self.assertGreater(len(events), 0)
        # Invariant: Events must be subset of series index
        self.assertTrue(all(e in prices.index for e in events))

    def test_pca_weights(self):
        np.random.seed(42)
        returns = np.random.normal(0, 0.02, size=(500, 3))
        cov = np.cov(returns, rowvar=False)
        
        w = pca_weights(cov, risk_target=1.0)
        self.assertEqual(len(w), 3)
        # Check that portfolio variance matches target squared
        port_var = np.dot(w.T, np.dot(cov, w))
        self.assertAlmostEqual(port_var, 1.0, places=4)

    def test_etf_trick_spread(self):
        dates = pd.date_range("2026-01-01", periods=10, freq="1D")
        prices = pd.DataFrame({
            "A": [100.0, 102.0, 104.0, 103.0, 105.0, 107.0, 106.0, 108.0, 110.0, 112.0],
            "B": [50.0, 51.0, 52.0, 51.5, 52.5, 53.5, 53.0, 54.0, 55.0, 56.0]
        }, index=dates)
        
        # Long A (+1), Short 2*B (-2)
        weights = pd.DataFrame({
            "A": [1.0] * 10,
            "B": [-2.0] * 10
        }, index=dates)
        
        index_series = etf_trick(prices, weights)
        self.assertEqual(len(index_series), 10)
        self.assertEqual(index_series.iloc[0], 1.0)
        self.assertFalse(index_series.isna().any())


if __name__ == '__main__':
    unittest.main()
